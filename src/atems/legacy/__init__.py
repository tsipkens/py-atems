"""
atems.legacy: old call signatures, kept so that existing scripts keep working.

    from atems.legacy import tools, agg, pp

Each of these is the corresponding atems module with the old behaviour
restored where it changed:

  tools : imshow, imshow0, imshow2, imshow_binary(0/2), imshow_beside, imshow_yolo,
          imshow_usamy_pp, imshow_usamy_combined, imshow_agg, load_dm3, _rgb;
          load_imgs(..., detect=False) returns a bare list.
  agg   : seg_* return the old tuples/lists (not a SegResult); seg_cnn,
          analyze_binary, compute_iou_matrix and the DataFrame helpers
          get_binary, crop, autocrop, crop_agg, imshow, match, overlap.
  pp    : pcm, edm_sbs, hough_simple, hough_kook2 modify the Aggs in place
          and return the old values; seg_usamy returns the old tuples.

The repo-root shims (`import tools`, `import agg`, `import pp`, used by old
scripts) resolve to these modules. New code should use `from atems import
tools, agg, pp`. See docs/CHANGES.md, section 9.
"""
