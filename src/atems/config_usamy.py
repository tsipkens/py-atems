"""Load the usamy settings from atems/config/usamy.yaml.

Edit config/usamy.yaml (or point ATEMS_USAMY_CONFIG at your own copy), not
this file. Each top-level YAML key is exposed in upper case:

    from atems import config_usamy as config
    agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO,
                  device=config.DEVICE, **config.YGMAP)

Call load(path) to get the settings as a dict.
"""
import os

from .tools import load_config
from .paths import CONFIG_DIR

DEFAULT_PATH = CONFIG_DIR / 'usamy.yaml'


def load(path=None):
    """Return the usamy settings as a dict with upper-case keys."""
    path = path or os.getenv('ATEMS_USAMY_CONFIG') or DEFAULT_PATH
    return {key.upper(): value for key, value in (load_config(path) or {}).items()}


globals().update(load())
