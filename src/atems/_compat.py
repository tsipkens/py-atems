"""
Old top-level module names (import tools / agg / pp / det / dm_lib /
config_usamy) as aliases of the atems subpackages.

The repo root holds one-line shim files (tools.py, agg.py, ...) that call
install(). An import hook then maps e.g. `tools.progress` to the existing
`atems.tools.progress` module object, so there is a single copy of every
module (isinstance checks and module-level settings behave as expected).
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

ALIASES = {
    'tools': 'atems.tools',
    'agg': 'atems.agg',
    'pp': 'atems.pp',
    'det': 'atems.det',
    'dm_lib': 'atems.dm_lib',
    'config_usamy': 'atems.config_usamy',
}


def _target(name):
    top, _, rest = name.partition('.')
    if top not in ALIASES:
        return None
    return ALIASES[top] + ('.' + rest if rest else '')


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if _target(name) is None:
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return importlib.import_module(_target(spec.name))

    def exec_module(self, module):
        pass


_FINDER = _AliasFinder()
_warned = set()


def install(name):
    """Alias the old top-level module `name`; called from the repo-root shims."""
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    if name not in _warned:
        _warned.add(name)
        warnings.warn(f'`import {name}` is deprecated; use `from atems import {name}` '
                      f'(see docs/CHANGES.md).', FutureWarning, stacklevel=3)
    module = importlib.import_module(ALIASES[name])
    sys.modules[name] = module
    return module
