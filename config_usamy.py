"""Load the usamy settings from config/usamy.yaml.

Edit config/usamy.yaml, not this file. Each top-level YAML key is exposed in
upper case, so existing scripts keep working:

    import config_usamy as config
    agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO,
                  device=config.DEVICE, **config.YGMAP)

Set the environment variable ATEMS_USAMY_CONFIG to load a different file,
or call load(path) to get the settings as a dict.
"""
import os
from pathlib import Path

from tools import load_config

DEFAULT_PATH = Path(__file__).resolve().parent / 'config' / 'usamy.yaml'


def load(path=None):
    """Return the usamy settings as a dict with upper-case keys."""
    path = path or os.getenv('ATEMS_USAMY_CONFIG') or DEFAULT_PATH
    return {key.upper(): value for key, value in (load_config(path) or {}).items()}


globals().update(load())
