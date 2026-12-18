"""Run aggregate and primary-particle YGMAP together."""

import matplotlib.pyplot as plt

from atems import agg, pp, tools
from atems import config_usamy as config


# Change this path to select the images for this workflow.
# IMAGE_FOLDER = Path(__file__).resolve().parent / "images2"
# imgs, pixsizes, fns = tools.load_microscopy_images(IMAGE_FOLDER)
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

imgs_binary, imgs_detect, imgs_labeled = agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO, device=config.DEVICE, return_detections=True, **config.YGMAP,)

aggs = agg.Aggs(imgs_binary, pixsizes, imgs, fns, imgs_labeled=imgs_labeled)
aggs.show()

imgs_binary_pp, particles, imgs_detect_pp = pp.seg_usamy(imgs, pixsizes, aggregate_masks=imgs_binary, yolo_opts=config.PP_YOLO, device=config.DEVICE, return_particles=True, return_detections=True, **config.YGMAP_PP,)

if config.SHOW_RESULTS:
    tools.show(imgs, imgs_binary, instances=particles, pixsizes=pixsizes, fill=0)
plt.show()
