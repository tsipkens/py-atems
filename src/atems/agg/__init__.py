"""
agg: aggregate segmentation and characterization.

  agg.seg_*         segmentation methods (agg.segment) -> agg.SegResult
  agg.Aggs          table of aggregates + images/masks (agg.aggs)
  agg.metrics       shape metrics (box counting, moments, ...)

Old names (analyze_binary, seg_cnn, get_binary, crop, ...) and the old
seg_* return values: atems.legacy.agg.
"""

from .segment import *  # noqa: F401,F403
from .segment import __all__ as _seg_all
from .aggs import Aggs, match_detects_to_aggs
from .metrics import box_counting, gyration, get_perimeter2, measure_labels
from .result import SegResult

__all__ = list(_seg_all) + ['Aggs', 'SegResult', 'match_detects_to_aggs', 'box_counting',
                            'gyration', 'get_perimeter2', 'measure_labels']
