"""
Old top-level module names (import tools / agg / pp / det / dm_lib /
config_usamy) as aliases of atems modules, for old scripts.

The repo root holds small shim files (tools.py, agg.py, ...) that call
install(). `tools`, `agg` and `pp` resolve to the legacy views in
atems.legacy (old signatures and return values); their submodules
(`tools.progress`, `agg.aggs`, ...) resolve to the real atems modules, so
there is a single copy of every module and class (isinstance checks and
module-level settings behave as expected). `pp.pp` is the legacy pp view.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

ALIASES = {  # top-level name -> module it resolves to
    'tools': 'atems.legacy.tools',
    'agg': 'atems.legacy.agg',
    'pp': 'atems.legacy.pp',
    'det': 'atems.det',
    'dm_lib': 'atems.dm_lib',
    'config_usamy': 'atems.config_usamy',
}
PACKAGES = {  # top-level name -> package its submodules come from
    'tools': 'atems.tools',
    'agg': 'atems.agg',
    'pp': 'atems.pp',
    'det': 'atems.det',
    'dm_lib': 'atems.dm_lib',
}
SPECIAL = {'pp.pp': 'atems.legacy.pp'}  # old `import pp.pp as pp`


def _target(name):
    if name in SPECIAL:
        return SPECIAL[name]
    top, _, rest = name.partition('.')
    if not rest:
        return ALIASES.get(top)
    if top not in PACKAGES:
        return None
    return PACKAGES[top] + '.' + rest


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
        warnings.warn(f'`import {name}` is deprecated and gives the old signatures '
                      f'(atems.legacy); use `from atems import {name}` (see docs/CHANGES.md, '
                      f'section 9).', FutureWarning, stacklevel=3)
    module = importlib.import_module(ALIASES[name])
    sys.modules[name] = module
    return module
