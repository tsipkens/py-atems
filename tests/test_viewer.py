"""Browser viewer (atems.view / Aggs.view): endpoints, masks, flags, inputs."""

import io
import json
import os
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

import atems
from atems import agg, viewer as atems_viewer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get(url, data=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.headers.get('Content-Type'), r.read()


def test_label_colours_match_static_figures():
    """The viewer's mask palette and JS primaries use tools.PALETTE, like the static figures."""
    import re
    from matplotlib.colors import to_hex
    from atems import tools
    cv = atems_viewer.convert
    assert tools.PALETTE == tools.colors.PALETTE and len(tools.PALETTE) == 10
    assert [to_hex(np.array(c) / 255).upper() for c in tools.PALETTE_RGB] == tools.PALETTE
    assert tools.MASK_COLOR == tools.PALETTE[0] and tools.MASK_RGB == tools.PALETTE_RGB[0]
    # binary masks -> index 1 -> first colour; label k -> PALETTE[(k-1) % 10], cycling evenly
    assert cv.N_INDEX % len(tools.PALETTE) == 0
    labels = np.arange(0, 600).reshape(20, 30)
    idx = cv.mask_to_index(labels)
    k = labels[labels > 0]
    assert (cv.PALETTE[idx[labels > 0]] == np.array(tools.PALETTE_RGB)[(k - 1) % 10]).all()
    assert tuple(cv.PALETTE[cv.mask_to_index(np.eye(3, dtype=bool))[0, 0]]) == tools.PALETTE_RGB[0]
    # same list in the front end
    html = open(os.path.join(os.path.dirname(cv.__file__), 'static', 'index.html'),
                encoding='utf-8').read()
    js = re.search(r'const LABEL_COLORS = \[(.*?)\];', html, re.S).group(1)
    assert re.findall(r'"(#[0-9A-Fa-f]{6})"', js) == tools.PALETTE


@pytest.fixture(scope='module')
def aggs(sample, ref_kmeans):
    imgs, pixsizes, fns = sample
    return agg.Aggs(ref_kmeans, pixsizes, imgs, fns, verbose=False)


@pytest.fixture
def kw(tmp_path):
    return dict(flags_path=str(tmp_path / 'flags.json'), cache_dir=str(tmp_path / 'cache'),
                prewarm=False)


def test_view_arrays_and_flags(sample, ref_kmeans, kw):
    imgs, pixsizes, fns = sample
    v = atems.view(imgs, ref_kmeans, pixsizes=pixsizes, names=fns, **kw)
    try:
        ct, body = _get(v.url)
        assert ct.startswith('text/html') and b'atems viewer' in body
        idx = json.loads(_get(v.url + 'index')[1])
        assert len(idx) == len(imgs) and all(x['has_mask'] for x in idx)
        assert (idx[0]['h'], idx[0]['w']) == imgs[0].shape
        assert idx[0]['name'] == os.path.splitext(os.path.basename(fns[0]))[0]
        assert idx[0]['pixsize'] == pytest.approx(pixsizes[0])

        for q, ct_want in [('', 'image/jpeg'), ('?thumb=1', 'image/jpeg'),
                           ('?full=1', 'image/jpeg')]:
            ct, body = _get(f'{v.url}img/1{q}')
            assert ct == ct_want and len(body) > 1000
        im = Image.open(io.BytesIO(_get(v.url + 'img/1?full=1')[1]))
        assert im.size == imgs[1].shape[::-1]

        m = Image.open(io.BytesIO(_get(v.url + 'mask/1?full=1')[1]))
        a = np.asarray(m)
        assert m.mode == 'P' and m.info.get('transparency') == 0
        assert a.shape == ref_kmeans[1].shape and set(np.unique(a)) <= {0, 1}
        assert np.array_equal(a > 0, ref_kmeans[1] > 0)

        _get(v.url + 'flag', {'i': 2, 'flag': True})
        _get(v.url + 'flag', {'i': 4, 'flag': True})
        _get(v.url + 'flag', {'i': 4, 'flag': False})
        assert v.flagged_indices == [2]
        with open(kw['flags_path']) as f:
            assert json.load(f) == {idx[2]['name']: True}

        with pytest.raises(urllib.error.HTTPError) as e:
            _get(v.url + 'img/99')
        assert e.value.code == 404
    finally:
        v.stop()

    # flags persist across sessions
    v2 = atems.view(imgs, ref_kmeans, names=fns, **kw)
    try:
        assert v2.flagged_indices == [2]
    finally:
        v2.stop()


def test_view_matches_masks_by_name(kw):
    """A named SegResult (and primaries) are matched to named images by file name."""
    from atems.utils import ImageList
    labs = [np.full((20, 30), k + 1, np.uint8) for k in range(3)]
    fns = ['d/a.tif', 'd/b.tif', 'd/c.tif']
    imgs = ImageList([np.zeros((20, 30), np.uint8)] * 3, fns)
    seg = agg.SegResult(labeled=labs[::-1], fnames=fns[::-1])
    recs = agg.SegResult([np.zeros((20, 30), bool)], fnames=['c.png'],
                         extra={'particles': [[{'mask': np.ones((2, 2), bool),
                                                'crop_box': [5, 5, 7, 7]}]]})
    v = atems.view(imgs, seg, primaries=recs, **kw)
    try:
        assert [int(m.max()) for m in v.dataset.masks] == [1, 2, 3]
        assert v.dataset.names == ['a', 'b', 'c']
        (pp,) = v.dataset.primaries.values()
        assert [r is not None for r in pp] == [False, False, True]
    finally:
        v.stop()


def test_aggs_view_labels_and_subset(aggs, kw):
    v = aggs.view(**kw)
    try:
        idx = json.loads(_get(v.url + 'index')[1])
        assert len(idx) == len(aggs.labels)
        a = np.asarray(Image.open(io.BytesIO(_get(v.url + 'mask/0?full=1')[1])))
        assert a.max() == aggs.labels[0].max()  # one colour index per aggregate
    finally:
        v.stop()

    # outlines: same colours, only boundary pixels, 2 px wide, touching labels separated
    lab = np.zeros((40, 60), np.uint8)
    lab[5:35, 5:30], lab[5:35, 30:55] = 1, 2
    o = np.asarray(Image.open(io.BytesIO(atems_viewer.convert.encode_outline(lab, None, 2))))
    assert set(np.unique(o)) == {0, 1, 2}
    assert o[20, 5] == o[20, 6] == 1 and o[20, 7] == 0 and o[20, 17] == 0  # 2 px ring
    assert o[20, 28] == o[20, 29] == 1 and o[20, 30] == o[20, 31] == 2     # shared edge
    v = aggs.view(**kw)
    try:
        ct, body = _get(v.url + 'outline/0')
        assert ct == 'image/png' and len(body) > 100
    finally:
        v.stop()

    big = aggs[aggs.da > aggs.da.median()]
    v = big.view(img_ids=[0], **kw)
    try:
        a = np.asarray(Image.open(io.BytesIO(_get(v.url + 'mask/0?full=1')[1])))
        kept = set(big.df.label[big.df.img_id == 0])
        assert set(np.unique(a)) - {0} == kept  # labels <= 250 map to themselves
        _get(v.url + 'flag', {'i': 0, 'flag': True})
        assert v.flagged_indices == [0]
    finally:
        v.stop()


def test_aggs_view_circles(aggs, kw):
    """da / dp / Rg circles per aggregate, radii in pixels as in Aggs._annotate."""
    sub = aggs.assign(dp_pcm=aggs.da / 4)
    v = sub.view(circles=('da', 'dp', 'Rg'), dp_type='pcm', **kw)
    try:
        idx = json.loads(_get(v.url + 'index')[1])
        rows = sub.df[sub.df.img_id == 0]
        assert idx[0]['circ'] == (len(rows) > 0)
        c = json.loads(_get(v.url + 'circ/0')[1])
        assert len(c) == len(rows)
        r = rows.iloc[0]
        assert c[0]['x'] == pytest.approx(r.cx + 0.5, abs=0.01)
        assert c[0]['y'] == pytest.approx(r.cy + 0.5, abs=0.01)
        assert c[0]['da'] == pytest.approx(r.da / 2 / r.pixsize, abs=0.01)
        assert c[0]['dp'] == pytest.approx(r.dp_pcm / 2 / r.pixsize, abs=0.01)
        assert c[0]['Rg'] == pytest.approx(r.Rg / r.pixsize, abs=0.01)
    finally:
        v.stop()

    # default: da only when there is no dp column; circles=None turns them off
    v = aggs.view(img_ids=[0], **kw)
    try:
        c = json.loads(_get(v.url + 'circ/0')[1])
        assert c and all(set(x) == {'x', 'y', 'da'} for x in c)
    finally:
        v.stop()
    v = aggs.view(img_ids=[0], circles=None, **kw)
    try:
        assert json.loads(_get(v.url + 'index')[1])[0]['circ'] is False
        assert json.loads(_get(v.url + 'circ/0')[1]) == []
    finally:
        v.stop()
    with pytest.raises(ValueError):
        aggs.view(circles=('foo',), **kw)


@pytest.mark.parametrize('method', ['close', 'exit'])
def test_close_exit_alias_stop(aggs, kw, method):
    v = aggs.view(img_ids=[0], **kw)
    getattr(v, method)()
    assert not v.running
    with pytest.raises(OSError):  # server is gone (connection refused or timed out)
        _get(v.url + 'index')
    getattr(v, method)()  # second call is a no-op


def test_primaries(aggs, kw):
    a = aggs.copy()
    lab = a.labels[0]
    row = a.df[a.df.img_id == 0].iloc[0]
    r_in, c_in = np.argwhere(lab == row.label)[len(np.argwhere(lab == row.label)) // 2]
    r_out, c_out = np.argwhere(lab == 0)[0]
    # Hough-style circles (centers as row, col): one in the aggregate, one in background
    a._set_primaries('kook', circles={0: (np.array([[r_in, c_in], [r_out, c_out]]),
                                          np.array([10, 12]))})
    # uSAMY-style records: local masks + crop_box; rejected and background ones dropped
    disk = np.hypot(*np.mgrid[-8:9, -8:9]) <= 8

    def rec(r, c, status='accepted'):
        return {'mask': disk, 'crop_box': [int(c) - 8, int(r) - 8, int(c) + 9, int(r) + 9],
                'status': status}
    recs = [[] for _ in a.labels]
    recs[0] = [rec(r_in, c_in), rec(r_out + 8, c_out + 8), rec(r_in, c_in, 'small_mask')]

    v = a.view(img_ids=[0, 1], primaries={'Hough': 'kook', 'uSAMY': recs}, **kw)
    try:
        idx = json.loads(_get(v.url + 'index')[1])
        assert idx[0]['pp'] == ['Hough', 'uSAMY'] and idx[1]['pp'] == ['uSAMY']
        h = json.loads(_get(v.url + 'pp/0?m=Hough')[1])
        assert h == [{'x': c_in + 0.5, 'y': r_in + 0.5, 'r': 10.0, 'a': int(row.label)}]
        u = json.loads(_get(v.url + 'pp/0?m=uSAMY')[1])
        assert len(u) == 1 and u[0]['d'].startswith('M') and u[0]['a'] == row.label
        assert json.loads(_get(v.url + 'pp/1?m=uSAMY')[1]) == []
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(v.url + 'pp/0?m=nope')
        assert e.value.code == 404
    finally:
        v.stop()

    # only particles inside aggregates of the (filtered) table
    sub = a[(a.df.img_id != 0) | (a.df.label != row.label)]
    v = sub.view(img_ids=[0], primaries='kook', **kw)
    try:
        assert json.loads(_get(v.url + 'index')[1])[0]['pp'] == ['Hough (Kook)']
        assert json.loads(_get(v.url + 'pp/0?m=Hough (Kook)'.replace(' ', '%20'))[1]) == []
    finally:
        v.stop()

    with pytest.raises(ValueError, match='hough_simple'):
        aggs.view(primaries='hough_simple', **kw)


def test_hough_simple_stores_circles(aggs):
    from atems import pp
    big = aggs.sort('da', ascending=False)[:3]
    out = pp.hough_simple(big)
    circles = out.primary_shapes('hough_simple')
    assert set(circles) <= set(big.df.img_id)
    n = 0
    for img_id, (centers, radii) in circles.items():
        assert centers.shape == (len(radii), 2)
        lab = big.labels[img_id]
        kept = set(big.df.label[big.df.img_id == img_id])
        assert all(lab[int(r), int(c)] in kept for r, c in centers)  # image coordinates, inside
        n += len(radii)
    assert n > 0 and n == out.n_pp_hough_simple.sum() and aggs.primaries.empty


@pytest.mark.slow
def test_hough_kook2_scalar_columns(aggs):
    from atems import pp
    from atems.legacy import pp as legacy_pp
    sub = aggs.by_image(int(aggs.df.img_id.iloc[0]))
    out = pp.hough_kook2(sub)
    assert 'Pp_kook' not in out.df and out.df.dtypes['n_pp_kook'].kind == 'i'
    assert out.n_pp_kook.sum() > 0
    # legacy rebuilds the old per-aggregate dicts from aggs.primaries, consistently
    old = sub.copy()
    legacy_pp.hough_kook2(old)
    for aa in out.index:
        Pp = old.df.at[aa, 'Pp_kook']
        assert Pp['Np'] == out.loc[aa, 'n_pp_kook'] == len(Pp['radii'])
        assert np.isclose(Pp['dpg'], out.loc[aa, 'dp_kook'], equal_nan=True)
        assert np.isclose(old.loc[aa, 'dp_kook'], out.loc[aa, 'dp_kook'], equal_nan=True)


def test_view_paths_dtypes_missing_masks(tmp_path, kw):
    paths = sorted(os.path.join(ROOT, 'images', f) for f in os.listdir(os.path.join(ROOT, 'images'))
                   if f.lower().endswith('.tif'))[:2]
    mpath = str(tmp_path / 'm.png')
    Image.fromarray(np.pad(np.full((50, 50), 255, np.uint8), 100)).save(mpath)
    img16 = (np.random.default_rng(0).random((60, 90)) * 4000).astype(np.uint16)
    imgf = np.random.default_rng(1).normal(size=(60, 90)).astype(np.float32)
    v = atems.view(paths + [img16, imgf], [mpath, None, np.zeros((60, 90), bool), None], **kw)
    try:
        idx = json.loads(_get(v.url + 'index')[1])
        assert [x['has_mask'] for x in idx] == [True, False, True, False]
        assert idx[0]['name'] == os.path.splitext(os.path.basename(paths[0]))[0]
        assert idx[2]['name'] == 'img_0002' and idx[0]['pixsize'] is None
        for i in range(4):
            assert _get(f'{v.url}img/{i}')[0] == 'image/jpeg'
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(v.url + 'mask/1')
        assert e.value.code == 404
    finally:
        v.stop()


def test_port_in_use_is_skipped(kw):
    import socket
    s = socket.socket()
    s.bind(('0.0.0.0', 0))  # wildcard listener, like `python -m http.server`
    s.listen()
    port = s.getsockname()[1]
    try:
        v = atems.view([np.zeros((20, 30), np.uint8)], port=port, **kw)
        try:
            assert v.url != f'http://127.0.0.1:{port}/'
            assert json.loads(_get(v.url + 'index')[1])[0]['w'] == 30
        finally:
            v.stop()
    finally:
        s.close()


def test_clear_cache(tmp_path):
    d = tmp_path / 'c'
    d.mkdir()
    (d / 'x').write_text('1')
    atems_viewer.clear_cache(str(d))
    assert not d.exists()


def test_wait_returns_when_pages_close(kw):
    import threading
    import time
    v = atems.view([np.zeros((20, 30), np.uint8)], **kw)
    v.presence.grace = 0.5
    token = json.loads(_get(v.url + '_atems_viewer')[1])['token']
    post = lambda what, body: urllib.request.urlopen(  # noqa: E731
        urllib.request.Request(v.url + what, data=body.encode(), method='POST'), timeout=5)
    say = lambda what, pid: post(what, f'{pid} {token}')  # noqa: E731
    done = []
    t = threading.Thread(target=lambda: done.append(v.wait()))
    t.start()
    try:
        time.sleep(1.0)
        assert t.is_alive()                      # no page opened yet -> keeps waiting
        post('hello', 'old')                     # a tab left from an earlier viewer (no token)
        post('hello', 'old2 0123456789abcdef')   # ... or another server's token
        assert not v.presence.pages
        say('hello', 'a')
        say('hello', 'b')                        # a second tab / notebook frame
        say('bye', 'a')
        time.sleep(1.0)
        assert t.is_alive()                      # 'b' still open
        say('bye', 'b')
        say('hello', 'b2')                       # reload within the grace period
        time.sleep(1.0)
        assert t.is_alive()
        say('bye', 'b2')                         # really closed
        t.join(timeout=5)
        assert not t.is_alive() and done == [[]] and not v.running
    finally:
        v.stop()
