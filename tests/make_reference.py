"""
Generate reference outputs for the regression tests (tests/reference/).

Run once from the repository root, on the code whose behaviour should be
preserved:

    python tests/make_reference.py

Only re-run deliberately, when a change in computed values is intended (and
record that change in docs/CHANGES.md).
"""

import json
import os
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
warnings.simplefilter('ignore', DeprecationWarning)

# Written for the original (pre-package) code; the old signatures it uses
# (tuple returns, in-place pp methods) are in atems.legacy.
from atems.legacy import tools, agg, pp  # noqa: E402

OUT = os.path.join(ROOT, 'tests', 'reference')


def main():
    os.makedirs(OUT, exist_ok=True)

    imgs, pixsizes, fns = tools.load_imgs('images', detect=True)
    with open(os.path.join(OUT, 'load.json'), 'w') as f:
        json.dump({'fnames': [os.path.basename(x) for x in fns],
                   'shapes': [list(np.shape(i)) for i in imgs],
                   'pixsizes': [float(p) for p in pixsizes]}, f, indent=2)

    km, _, _ = agg.seg_kmeans(imgs, pixsizes, v='v6.1')
    np.savez_compressed(os.path.join(OUT, 'masks_kmeans.npz'), *[np.asarray(m, bool) for m in km])
    otsu = agg.seg_otsu(imgs, pixsizes)
    np.savez_compressed(os.path.join(OUT, 'masks_otsu.npz'), *[np.asarray(m, bool) for m in otsu])

    # Aggregate table and primary-particle sizes from the stored k-means masks.
    aggs = agg.Aggs(km, pixsizes, imgs, fns)
    df = aggs.df.drop(columns=['fname']).copy()
    df['dp_pcm_v1s'] = pp.pcm(agg.Aggs(km, pixsizes, imgs, fns), opts='v1.s')['dp_pcm'].values
    df['dp_pcm_v1g'] = pp.pcm(agg.Aggs(km, pixsizes, imgs, fns), opts='v1.g')['dp_pcm'].values
    a_edm, _, _, S_fit = pp.edm_sbs(agg.Aggs(km, pixsizes, imgs, fns))
    df['dp_edm'] = a_edm['dp_edm'].values
    df['sg_edm'] = a_edm['sg_edm'].values
    df.to_csv(os.path.join(OUT, 'aggs.csv'), index=False, float_format='%.10g')
    np.save(os.path.join(OUT, 'edm_S_fit.npy'), S_fit)

    # Same, with edge aggregates removed (exercises the filters in _label_image).
    df2 = agg.Aggs(km, pixsizes, imgs, fns, remove_edge_aggs=True).df.drop(columns=['fname'])
    df2.to_csv(os.path.join(OUT, 'aggs_noedge.csv'), index=False, float_format='%.10g')
    print(f'Wrote reference data to {OUT} ({len(df)} aggregates).')


if __name__ == '__main__':
    main()
