"""
tools: shared utilities for py-atems.

  tools.plot      browsing/plotting (raster images + vector annotations)
  tools.image     raster helpers (normalisation, burned-in overlays)
  tools.files     loading/saving images, pixel sizes and results
  tools.metrics   mask comparisons, pair correlation
  tools.progress  progress bar and status text

Everything is re-exported here, so `tools.show(...)`, `tools.load_imgs(...)`
and all legacy names (`tools.imshow_binary2`, ...) keep working.
"""

from .progress import tqdm2, textdone, textblue, GREEN, BLUE, GRAY, RESET
from .image import (to_uint8, to_rgb, _rgb, nice_length, scale_label, overlay_scale, render,
                    draw_yolo_detections, draw_microsam_particles, enhance_contrast,
                    bbox2mask, MASK_RGB, PALETTE_RGB)
from .files import (ImageSet, load_config, load_imgs, detect_footer_scale, extract_scale_bar, load_dm,
                    load_dm3, load_microscopy_images, read_images, load_pixsizes,
                    write_pixsizes, save_data, load_data, write_aggs, write_images,
                    write_binary, write_yolo_detections, dm32img)
from .metrics import Indexer, pcf, iou, compare_count
from .plot import (show, draw, Browser, save_fig, resolve_idx, add_image, add_masks,
                   add_instances, add_paths, label_paths, add_circles, add_points, add_boxes,
                   add_text, add_scalebar, add_detections, loghist, palette, value_norm,
                   value_colors, colorbar_decorator, set_plot_defaults, DEFAULTS, MASK_COLOR, PALETTE, PALETTES, OKABE_ITO,
                   ANNOT,
                   # legacy names
                   imshow, imshow0, imshow2, imshow_binary, imshow_binary0, imshow_binary2,
                   imshow_beside, imshow_yolo, imshow_usamy_pp, imshow_usamy_combined,
                   imshow_agg)
