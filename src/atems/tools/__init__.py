"""
tools: shared utilities for py-atems.

  tools.plot      static plotting (raster images + vector annotations);
                  for scrolling through many images see atems.view
  tools.image     raster helpers (normalisation, burned-in overlays)
  tools.colors    the label palette, shared with the viewer
  tools.files     loading/saving images, pixel sizes and results
  tools.metrics   mask comparisons, pair correlation
  tools.progress  progress bar and status text

Everything is re-exported here (`tools.show(...)`, `tools.load_imgs(...)`).
The old names (`tools.imshow_binary2`, `tools.load_dm3`, ...) are in
atems.legacy.tools.
"""

from .progress import (tqdm2, header, textdone, textwarn, textblue, GREEN, BLUE, GRAY, RESET)
from .image import (to_uint8, to_rgb, nice_length, scale_label, overlay_scale, render,
                    draw_yolo_detections, draw_microsam_particles, enhance_contrast,
                    bbox2mask, MASK_RGB, PALETTE_RGB)
from .files import (ImageSet, load_config, load_imgs, detect_footer_scale, extract_scale_bar,
                    load_dm, load_dm_meta, DM_META_TAGS, load_microscopy_images, read_images,
                    read_image, load_pixsizes,
                    write_pixsizes, save_data, load_data, save_workspace, load_workspace,
                    write_aggs, write_images,
                    write_binary, write_yolo_detections, dm32img)
from .metrics import Indexer, pcf, iou, compare_count
from .plot import (show, draw, Grid, save_fig, resolve_idx, add_image, add_masks,
                   add_instances, add_paths, label_paths, add_circles, add_points, add_boxes,
                   add_text, add_scalebar, add_detections, loghist, palette, value_norm,
                   value_colors, colorbar_decorator, set_plot_defaults, DEFAULTS, MASK_COLOR,
                   PALETTE, PALETTES, OKABE_ITO, ANNOT)
