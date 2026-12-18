"""The old top-level names (import tools / agg / pp ...) alias the atems modules."""

import subprocess
import sys
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_old_imports_alias_atems():
    with pytest.warns(FutureWarning):
        import tools  # noqa: F401  (root shim)
    import agg
    import pp
    import pp.pp as pp_mod
    import tools.progress
    from tools.progress import tqdm2
    import atems

    assert tools is atems.tools
    assert agg is atems.agg
    assert pp is atems.pp
    assert pp_mod is atems.pp.pp
    assert tools.progress is atems.tools.progress
    assert tqdm2 is atems.tools.progress.tqdm2
    assert agg.Aggs is atems.agg.Aggs


def test_old_script_style_runs():
    """A legacy-style script from the repo root, as in the main_x_* scripts."""
    code = ('import warnings; warnings.simplefilter("ignore")\n'
            'import tools, agg, pp, config_usamy\n'
            'import atems\n'
            'assert agg.Aggs is atems.agg.Aggs\n'
            'assert isinstance(config_usamy.YOLO, dict)\n')
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)
