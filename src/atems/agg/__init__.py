"""
agg: aggregate segmentation and characterization.

  agg.seg_*         segmentation methods (agg.segment) -> agg.SegResult
  agg.Aggs          table of aggregates + images/masks (agg.aggs)
  agg.analyze_binary(imgs_binary, pixsizes, imgs) -> agg.Aggs
  agg.metrics       shape metrics (box counting, moments, ...)
"""

from .segment import *  # noqa: F401,F403
from .segment import __all__ as _seg_all
from .aggs import (Aggs, analyze_binary, match_detects_to_aggs, compute_iou_matrix,
                   get_binary, crop, autocrop, crop_agg, imshow, match, overlap)
from .metrics import box_counting, gyration, get_perimeter2, measure_labels
from .result import SegResult

__all__ = list(_seg_all) + ['Aggs', 'analyze_binary', 'match_detects_to_aggs',
                            'compute_iou_matrix', 'get_binary', 'crop', 'autocrop', 'crop_agg',
                            'imshow', 'match', 'overlap', 'box_counting', 'gyration',
                            'get_perimeter2', 'measure_labels', 'SegResult']
