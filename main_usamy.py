"""Run aggregate and primary-particle YGMAP together."""

import matplotlib.pyplot as plt

from atems import agg, pp, tools
from atems import config_usamy as config


# Change this path to select the images for this workflow.
# IMAGE_FOLDER = Path(__file__).resolve().parent / "images2"
# imgs, pixsizes, fns = tools.load_microscopy_images(IMAGE_FOLDER)
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

# Aggregates: SegResult with .binary, .labeled (instances) and .detections (YOLO).
seg = agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO, device=config.DEVICE,
                    **config.YGMAP)

aggs = agg.Aggs(seg, pixsizes, imgs, fns)  # uses seg.labeled
aggs.show()

# Primary particles inside the aggregates; records in seg_pp.extra['particles'].
seg_pp = pp.seg_usamy(imgs, pixsizes, aggregate_masks=seg, yolo_opts=config.PP_YOLO,
                      device=config.DEVICE, return_particles=True, **config.YGMAP_PP)

if config.SHOW_RESULTS:
    tools.show(imgs, seg.binary, instances=seg_pp.extra['particles'], pixsizes=pixsizes, fill=0)
plt.show()

# To run in veiwer. 
# viewer = aggs.view(primaries=seg_pp)
# viewer.show()
