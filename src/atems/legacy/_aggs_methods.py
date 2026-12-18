"""Old agg.Aggs method names, mixed into agg.Aggs (kept for existing scripts)."""

import numpy as np


class LegacyAggsMixin:
    def get_binary(self, idx=None, cropped=False, padding=0):
        """Legacy: mask(s) of one/several/all aggregates; use Aggs.mask/masks."""
        if idx is not None and np.isscalar(idx):
            return self.mask(idx, crop=cropped, pad=padding)
        if isinstance(idx, slice):
            idx = self.df.index[idx]
        return self.masks(idx, crop=cropped, pad=padding)

    def get_crop(self, i, pad=10):
        """Legacy: use Aggs.crop."""
        return self.crop(i, pad)

    def get_objects_by_image(self, img_id):
        """Legacy: rows of one image as a list of dicts; use Aggs.by_image."""
        return self.by_image(img_id).df.to_dict('records')

    def imshow(self, idx=None, f_img=True, f_show=False, f_scale=False, f_text=True,
               f_diam=True, f_dp=True, f_encl=False, color=None, **kwargs):
        """Legacy: maps the f_* flags onto Aggs.show."""
        annotate = ['centroid'] + ['id'] * f_text + ['Rg', 'da'] * f_diam + ['dp'] * f_dp \
            + ['encl'] * f_encl
        if color is not None:
            kwargs['colors'] = [tuple(color)]
        kwargs.pop('alpha', None)
        return self.show(idx, annotate=annotate, scalebar=f_scale, **kwargs)

    def imshow1(self, idx=0, padding=50, dp_type=''):
        """Legacy: cropped view of aggregate(s); use Aggs.show_agg."""
        return self.show_agg(idx, pad=padding, dp_type=dp_type)
