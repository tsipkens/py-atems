"""
Locations of bundled configuration and of (large, not bundled) model files.

MODEL_DIR is, in order of preference:
  1. the ATEMS_MODEL_DIR environment variable,
  2. the MODEL_DIR environment variable (previous name),
  3. the models/ folder of the source checkout (repo root, for editable installs).
"""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_DIR / 'config'
REPO_DIR = PACKAGE_DIR.parent.parent  # src/atems -> repo root (editable install)


def model_dir():
    """Current model folder (re-reads the environment variables)."""
    env = os.getenv('ATEMS_MODEL_DIR') or os.getenv('MODEL_DIR')
    return Path(env) if env else REPO_DIR / 'models'


MODEL_DIR = model_dir()


def model_path(*parts):
    """Path of a model file below MODEL_DIR, e.g. model_path('YOLO-pp', 'ONNX', 'x.onnx')."""
    return model_dir().joinpath(*parts)
