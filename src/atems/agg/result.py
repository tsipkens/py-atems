"""SegResult: the common return type of the agg.seg_* and pp.seg_* methods."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class SegResult:
    """
    Output of a segmentation method, one entry per image in each list.

    binary     : list of 2D bool masks (always present).
    labeled    : list of 2D integer instance label images (0 = background),
                 for methods that separate touching instances (usamy,
                 microsam), else None.
    detections : list of YOLO detection dicts used as prompts (usamy), else None.
    extra      : method-specific outputs, e.g.
                   seg_kmeans: 'kmeans' (raw k-means masks), 'features' (if
                               keep_features=True)
                   usamy:      'records' (per-instance dicts, if return_instances)
                               and 'classes'
                   usamy_pp:   'particles' (per-particle dicts)
    method     : name of the method that produced the result.

    agg.Aggs(seg, pixsizes, imgs, fnames) accepts a SegResult directly and
    uses `labeled` when available (touching instances stay separate).
    """
    binary: list
    labeled: Optional[list] = None
    detections: Optional[list] = None
    extra: dict = field(default_factory=dict)
    method: str = ''

    def __len__(self):
        return len(self.binary)

    def __getitem__(self, i):
        """Binary mask of image i (seg[i] is shorthand for seg.binary[i])."""
        return self.binary[i]

    def __iter__(self):
        # Guard against accidental tuple unpacking of the old return values
        # (e.g. `imgs_binary, _, _ = agg.seg_kmeans(...)`), which would
        # otherwise silently unpack the list of masks.
        raise TypeError('SegResult is not iterable; use .binary (and .labeled, '
                        '.detections, .extra). Old tuple returns: atems.legacy.')

    def __repr__(self):
        parts = [f'{len(self.binary)} images']
        if self.labeled is not None:
            parts.append('labeled')
        if self.detections is not None:
            parts.append('detections')
        if self.extra:
            parts.append('extra=' + ','.join(self.extra))
        return f"SegResult({self.method or '?'}: {', '.join(parts)})"
