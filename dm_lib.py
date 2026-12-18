"""Deprecated alias of atems.dm_lib for old scripts; use `from atems import dm_lib`."""
import os as _os
import sys as _sys

try:
    import atems._compat as _compat
except ImportError:  # atems not installed: use the source tree next to this file
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'src'))
    import atems._compat as _compat

_compat.install(__name__)
