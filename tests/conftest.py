"""Shared fixtures: the sample images in images/ and the stored reference data."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, 'tests', 'reference')
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use('Agg')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: long-running test (deselect with -m "not slow")')


def _load_npz(name):
    with np.load(os.path.join(REF, name)) as d:
        return [d[f'arr_{i}'] for i in range(len(d.files))]


@pytest.fixture(scope='session')
def ref_load():
    with open(os.path.join(REF, 'load.json')) as f:
        return json.load(f)


@pytest.fixture(scope='session')
def ref_aggs():
    return pd.read_csv(os.path.join(REF, 'aggs.csv'))


@pytest.fixture(scope='session')
def ref_aggs_noedge():
    return pd.read_csv(os.path.join(REF, 'aggs_noedge.csv'))


@pytest.fixture(scope='session')
def ref_kmeans():
    return _load_npz('masks_kmeans.npz')


@pytest.fixture(scope='session')
def ref_otsu():
    return _load_npz('masks_otsu.npz')


@pytest.fixture(scope='session')
def sample():
    """(imgs, pixsizes, fnames) loaded from images/."""
    import tools
    return tools.load_imgs(os.path.join(ROOT, 'images'), detect=True)
