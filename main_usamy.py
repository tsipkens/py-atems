"""Run aggregate and primary-particle usamy together."""

import matplotlib.pyplot as plt

from atems import agg, pp, tools
from atems import config_usamy as config


# Change this path to select the images for this workflow.
# IMAGE_FOLDER = Path(__file__).resolve().parent / "images2"
# imgs, pixsizes, fns = tools.load_microscopy_images(IMAGE_FOLDER)
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

# Aggregates: SegResult with .binary, .labeled (instances) and .detections (YOLO).
seg = agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO, device=config.DEVICE,
                    **config.USAMY)

aggs = agg.Aggs(seg, pixsizes, imgs, fns)  # uses seg.labeled
aggs.show()
plt.show()

# Primary particles inside the aggregates: adds dp_usamy, dp_std_usamy, n_pp_usamy
# and keeps the particles in aggs.primaries (one row each; aggs.particles('usamy')).
aggs = pp.usamy(aggs, yolo_opts=config.PP_YOLO, device=config.DEVICE, **config.USAMY_PP)

if config.SHOW_RESULTS:
    shapes = aggs.primary_shapes('usamy')
    particles = [shapes.get(i, []) for i in range(len(imgs))]
    tools.show(imgs, seg.binary, instances=particles, pixsizes=pixsizes, fill=0)
plt.show()

# To run in viewer.
# viewer = aggs.view(primaries='usamy')
# viewer.show()
