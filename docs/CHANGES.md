# Overhaul: plotting, `Aggs`, and speed

This document describes the overhaul on the `refactor-overhaul` branch. It covers the new
layout, the new plotting and browsing tools, the new `Aggs` data structure, speed-ups,
bug fixes, and every place where **computed values differ from earlier versions**.

Legacy function names still work. They are thin wrappers around the new functions.

> **Later:** the code is now the installable package `atems`
> (`from atems import tools, agg, pp`), segmentation returns a `SegResult`, and the
> `pp` methods return a new `Aggs`. See [section 9](#9-package-atems-return-types-and-legacy-module).
> Examples in sections 1–8 use the older top-level imports (`import tools, agg, pp`); these
> now read `from atems.legacy import tools, agg, pp` (old signatures) or
> `from atems import tools, agg, pp` (current API).

---

## 1. Quick start

```python
import matplotlib.pyplot as plt
import tools, agg, pp

imgs, pixsizes, fns = tools.load_imgs('images', detect=True)
imgs_binary, _, _ = agg.seg_kmeans(imgs, pixsizes, v='v6.1')

aggs = agg.Aggs(imgs_binary, pixsizes, imgs, fns)   # = agg.analyze_binary(...)
pp.pcm(aggs)                                         # adds dp_pcm and dp

aggs                                  # summary statistics + table (HTML in Jupyter)
aggs.show()                           # page through images: masks, Rg/da/dp circles, ids
aggs.gallery(sort_by='da')            # page through cropped aggregates, largest first
aggs[aggs.da > 100].gallery()         # filter, then browse
aggs.show_agg(12).save('fig.pdf')     # one aggregate -> publication figure

tools.show(imgs, imgs_binary, pixsizes=pixsizes)   # any images + masks
plt.show()
```

---

## 2. New layout

| Before | After | Notes |
|---|---|---|
| `tools.py` (1300 lines) | `tools/` package | `tools/__init__.py` re-exports everything, so `tools.xxx` calls are unchanged. |
| | `tools/plot.py` | Browsing, plotting and publication export. |
| | `tools/image.py` | Raster helpers: `to_uint8`, `to_rgb`, `render`, `overlay_scale`, … |
| | `tools/files.py` | Loading and saving images, pixel sizes and data. |
| | `tools/metrics.py` | `iou`, `compare_count`, `pcf`, `Indexer`. |
| | `tools/progress.py` | `tqdm2`, `textdone`, `textblue`. |
| `agg/agg.py` | `agg/segment.py` | `seg_*` segmentation methods. |
| `agg/Aggs.py` + `analyze_binary` in `agg/agg.py` | `agg/aggs.py` | One `Aggs` class; `analyze_binary` now returns it. |
| duplicated helpers | `agg/metrics.py` | `box_counting`, `gyration`, `get_perimeter2`, `measure_labels`. |
| `pp/__init__.py` (empty) | exports `pcm`, `edm_sbs`, `hough_simple`, `hough_kook2`, `seg_usamy` | Both `import pp` and `import pp.pp as pp` work. |
| settings in `config_usamy.py` | `config/usamy.yaml` | `config_usamy.py` is now a small loader exposing the same upper-case names (`config.YOLO`, …), so scripts are unchanged. (The old name YGMAP was later replaced by usamy: the `ygmap`/`ygmap_pp` keys are now `usamy`/`usamy_pp`, i.e. `config.USAMY`/`config.USAMY_PP`.) Set `ATEMS_USAMY_CONFIG` to use another file. |

The class is now `agg.Aggs`. It used to be `agg.Aggs.Aggs`.

Other cleanup:
- The `reload` hack in `agg/__init__.py` is gone.
- Duplicate copies of `_rgb`, `get_perimeter2` and `box_counting` are gone.
- `tabulate` is no longer used.

---

## 3. Plotting and browsing (`tools.plot`)

### Design
- **Raster image, vector annotations.** The image is the only raster element. Mask
  outlines and fills, circles, boxes, text and the scale bar are matplotlib vector artists,
  so in PDF/SVG they stay editable in Illustrator or Inkscape.
- **Pixel coordinates throughout** (x = column, y = row). Crops (`window=`) and display
  downsampling (`max_px=`) never move annotations.
- **Fast overlays.** Mask contours come from OpenCV and are drawn as one `PathCollection`
  per panel, with holes handled correctly. The old code used one patch per contour and gave
  up above 50 objects.
- The old cv2 scale bar was burned into the image pixels. The new **vector scale bar**
  automatically picks a length of 1, 2 or 5 × 10ⁿ nm (or µm).

> **Later:** the paged `Browser` described below was replaced by a static `Grid`
> (no paging, no GUI or widget navigation), and browsing moved to a web viewer.
> See [section 10](#10-static-figures-and-the-browser-viewer).

### `tools.show(imgs, masks=None, *, labels, idx, pixsizes, instances, detections, titles, per_page=None, ...)`
One call replaces the separate `imshow`/`imshow_binary`/… calls with different index
ranges. It returns a **`Browser`** that pages through any number of images:

| Environment | Navigation |
|---|---|
| Qt/Tk window, or Jupyter with `%matplotlib widget` | `←/→` (or PgUp/PgDn) change page, `Home/End`, a page slider, and **double-click a panel** to open it alone at full resolution. Zoom and pan work as usual. |
| Jupyter or VS Code interactive window (inline backend) | ipywidgets slider plus ◀ ▶ buttons, if `ipywidgets` is installed (it is in `environment.yml`). |
| Scripts or non-interactive backends | `b.next()`, `b.prev()`, `b.goto(k)`, `b.save(...)`, `b.save_pages(folder)`. |

Arguments:
- `idx` accepts an int, list, slice or boolean array, and keeps the order you give.
- `labels` takes integer label images and gives one colour per instance.
- `instances` takes overlapping records, such as microSAM particles.
- `detections` takes YOLO dicts.
- `annotate=callback(ax, i)` adds custom layers.
- `per_page` defaults to **4** images per page for `tools.show`, `Aggs.show` and the legacy
  `imshow*` wrappers (24 crops for `Aggs.gallery`). Pass `per_page=9` for one call, or
  `tools.set_plot_defaults(per_page=9)` to change it for the session (also
  `gallery_per_page`).
- In Jupyter and the VS Code interactive window, each page is rendered to a PNG and shown in
  the widget. Previously the first call in a session could show only
  `<Figure size ... with N Axes>`.

Grids are downsampled for display (`max_px='auto'` gives 1600 px when there is more than
one panel). `Browser.save` always re-renders at full resolution.

### Building blocks
- `tools.draw(ax, img, masks, labels, ...)` draws one panel onto any Axes, for custom figures.
- The individual layers can be used directly: `add_image`, `add_masks`, `add_instances`,
  `add_circles`, `add_points`, `add_boxes`, `add_text`, `add_scalebar`, `add_detections`.

### Label colours
Images stay grayscale; only the mask/label colours are configurable.
- **Default palette:** a colourblind-safe Okabe–Ito subset (reddish purple, blue, bluish
  green, vermillion, sky blue). Orange, yellow and black are left out so labels don't clash
  with the amber da and black Rg circles. Replaced by a brighter 10-colour palette shared
  with the viewer (section 18); this subset is now `colors='okabe_ito_subset'`.
- **Named palettes:** pass `colors=` to `tools.show`, `tools.draw`, `Aggs.show` or
  `Aggs.gallery`:
  - `'okabe_ito'`, `'tol_bright'`, `'tol_muted'`, `'legacy'` (the previous colours)
  - any matplotlib colormap name (`'tab10'`, `'Set2'`, …)
  - `'glasbey'` for many distinct colours (needs the optional `colorcet` package; falls back
    to `tab20`)
  - or an explicit list. `tools.palette(name)` returns the list.
- **Colour by a value:** `aggs.show(color_by='da')` or `aggs.gallery(sort_by='da', color_by='da')`.
  - Fills each aggregate through `value_cmap` (default `'viridis'`), with one shared scale
    and a colorbar.
  - `norm='log'` gives a log scale (sizes); `norm='centered'` gives a scale symmetric about 0,
    for differences with a diverging map (`'berlin'`, `'vanimo'`, `'managua'`).
  - `colorbar=False` hides the colorbar.
  - `tools.show(imgs, labels=..., values=[{label: value}, ...])` does the same for any label
    images.
  - The yellow end of `viridis`, `cividis` and `plasma` is close to the amber da circle. For
    figures where that matters, pass `annotate` without `'da'` or use a map without yellow
    (e.g. `'cool'`).

### Publication export: `tools.save_fig(fig, 'fig.pdf' | '.svg' | '.png', dpi=300)`
- **PDF/SVG/EPS:** images are embedded as rasters at **native resolution** (interpolation
  is switched to `'none'` while saving). Everything else stays vector, and text is kept as
  real text (`svg.fonttype='none'`, `pdf.fonttype=42`).
- **Text labels are plain text** (no box behind them, no stroke "halo"). Matplotlib's path
  effects convert text to outlines in vector output. `add_text(..., box=True)` adds a
  translucent box and `halo=True` a stroke if needed.
- `Browser.save(path, page=…, items=[…])` and `Browser.save_pages(folder, fmt='pdf')` use
  `save_fig`.
- File size: a 2240×1952 image adds about 3 MB to a PDF at native resolution. Use
  `save_fig(..., native=False)` to resample at `dpi` instead.

### Raster output (PNG arrays)
`tools.render(img, masks, labels, boxes, ...)` returns an RGB array. It is used by
`write_images`, `write_yolo_detections` and similar writers. `draw_yolo_detections` and
`draw_microsam_particles` are kept.

### Legacy names → new functions
| Legacy | Now |
|---|---|
| `imshow`, `imshow2` | `show(...)` (4 per page by default; `per_page=` accepted). Still accepts `imshow(imgs, idx)` and returns `(fig, axes)`. |
| `imshow_binary`, `imshow_binary2` | `show(imgs, masks)`. Accepts `alpha` → `fill`, `colors` → `color`, and `pixsize=`. |
| `imshow0`, `imshow_binary0` | `draw(ax, ...)` on the current or given axes. |
| `imshow_beside` | Two-panel `Browser`. |
| `imshow_yolo` | `show(..., detections=...)`. |
| `imshow_usamy_pp`, `imshow_usamy_combined` | `show(..., instances=particles)`. |
| `imshow_agg(Aggs, ...)` | `Aggs.imshow(...)`. Requires an `agg.Aggs`. |
| `Aggs.imshow(idx, f_*)` | `Aggs.show(annotate=...)`. The `f_*` flags are mapped. |
| `Aggs.imshow1(idx, padding, dp_type)` | `Aggs.show_agg(idx, pad, dp_type)`. |
| `agg.imshow(Aggs, imgs, imgs_binary, idx)` | `Aggs.show_agg`. Still works with **old pickled DataFrames** (`rect`/`first_pixel`). |

---

## 4. `agg.Aggs`: lightweight, flexible, easy to browse

### Data model
```
aggs.df        pandas DataFrame, one row per aggregate, scalar columns only
               (index = id; img_id + label locate the aggregate)
aggs.labels    one integer label image per input image (uint8/uint16 when possible)
aggs.imgs      source images (optional; used for display only)
aggs.pixsizes, aggs.fnames
```
- **Masks are not stored per aggregate.** `aggs.mask(i)` is exactly
  `labels[img_id] == label` inside the bounding box. This is exact, O(bounding box), and
  keeps touching instances separate (USAMY `imgs_labeled`).
  - `mask(i, crop=True, pad=k)` returns the bounding box plus `k` pixels, clipped to the
    image.
  - `masks(...)` returns several masks. `get_binary(...)` is the legacy name.
- **Filtering returns a new `Aggs` that shares the image data:** `aggs[aggs.da > 50]`,
  `aggs.query('da > 50 and Df < 2')`, `aggs.sort('Rg')`, `aggs.by_image(3)`, `aggs[2:10]`,
  `aggs[[0, 4]]`.
- **DataFrame-style access:**
  - `aggs['da']`, `aggs.da`, `aggs.describe()`, `aggs.loc`, `aggs.iloc`, `len(aggs)`.
  - `aggs['new'] = …` adds a column.
  - Unknown attributes are forwarded to the DataFrame.
- **Compatibility columns:** `aggs['centroid']` (row, col) and `aggs['bbox']` are
  available as derived tuple columns.
- **Display:** `repr` shows a summary and statistics; Jupyter shows an HTML summary plus
  the table.
- **Plotting:** `show()`, `gallery()`, `show_agg()`. `annotate=` accepts any of
  `'centroid', 'id', 'Rg', 'da', 'dp', 'encl'`, and `dp_type='pcm'` selects `dp_pcm`.
- **`aggs.to_napari()`** opens the image stack, aggregate labels and centroid points, with
  every table column shown on hover. This is useful for very large datasets. napari is
  already installed alongside micro-sam.
- **Saving:** `aggs.save('data/aggs.pkl.gz', images=True)` writes one gzip file. Label
  images compress to almost nothing (285 kB for the sample set without images, 20 MB with
  images). Reload with `Aggs.load(path)`.
- **Other helpers:**
  - `aggs.to_excel(...)`.
  - `Aggs.concat([a1, a2])` combines datasets.
  - `Aggs.from_labels(imgs_labeled, ...)` builds an `Aggs` from label images.
  - `aggs.match_detections(dets)` matches YOLO detections to aggregates.
- **Image filters are now parameters:** `min_size`, `maxagg`, `remove_edge_aggs`,
  `max_coverage=0.25`, `max_edge_frac=0.2`. Their behaviour is unchanged.

### Columns
`id, img_id, label, fname, pixsize, num_pixels, area, da, Rg, cx, cy, r0, c0, r1, c1,
height, width, major_axis_length, minor_axis_length, aspect_ratio, eccentricity, solidity,
feret_diameter_max, perimeter, circularity, encl_cx, encl_cy, encl_r, encl_d, sphericity, Df`

Renamed or removed relative to the old `Aggs` / `analyze_binary`:
- `area_scaled` → `area`.
- `centroid` and `bbox` tuples → `cy, cx` and `r0, c0, r1, c1`. The tuples are still
  available as derived columns.
- `encl_c` → `encl_cx, encl_cy`.
- `seed_local`, `object_id` → `label`.
- `perimeter_p` was removed.
- `analyze_binary`'s `rect`, `first_pixel` and `length` are replaced by the bounding-box
  columns and the label images.

---

## 5. Values that differ from earlier versions

Each affected function header has a **CHANGED** note. Comparisons below use the six sample
images segmented with `seg_kmeans(v='v6.1')`.

### Identical (verified)
- **Aggregate table, compared with the old `Aggs` class:** `da`, `Rg`, `num_pixels`/`area`,
  `height`, `width`, `eccentricity`, `aspect_ratio`, `major/minor_axis_length` and `Df` are
  identical. Moments are now computed in a single vectorised pass.
- **`pp.pcm`:** `dp_pcm` is identical to the old implementation on all 52 aggregates
  (relative difference 0.0).
- **`pp.edm_sbs`:** per-aggregate `dp_edm`/`sg_edm` are identical.
- **`agg.seg_otsu`, `agg.bg_subtract`, `agg.rolling_ball_double`:** bit-identical output.

### Changed definitions (in `agg/metrics.py`, used by `Aggs`)
| Quantity | Before | Now | Effect on the sample images |
|---|---|---|---|
| `perimeter` | `max(dilation border count, midpoint length of skimage find_contours(...)[0])`. On a cropped mask, `[0]` was often an open fragment or a hole. | Outer contour through boundary-pixel centres + π (Steiner correction for the half-pixel inset). Holes are excluded. | Old values were too small for most large aggregates (by up to 3.6×). New values are within a few % of `skimage.measure.perimeter` (which also counts holes). |
| `circularity` | Uses the old perimeter. | Uses the new perimeter. | Lower, typically by 1–90 % for complex aggregates. |
| `encl_r`, `encl_d` | Distance from the bounding-box centre of the hull of `find_contours(...)[0]`. Not the minimum enclosing circle, and often a fragment. | True minimum enclosing circle (`cv2.minEnclosingCircle`) of the pixel centres + 0.5 px. | Old values were often far too small because only a contour fragment was used. |
| `sphericity` | `da / encl_d` with the old `encl_d`. | Uses the new `encl_d`. | Lower; old values could exceed 1. |
| `solidity` | `area / pixel count of skimage's convex image` (hull of pixel corners). | `area / number of pixel centres inside the hull of pixel centres` (Pick's theorem, exact). | +0.2 to +6.6 %. |
| `feret_diameter_max` | skimage. | Maximum distance between hull vertices + 1 px. | Within ±0.8 %. |
| Small-object filter | `remove_small_objects` with 4-connectivity. | 8-connected components (matching how aggregates are labelled). | Only affects diagonally connected fragments smaller than `min_size`. |

### `agg.analyze_binary`
It now returns `agg.Aggs`; it used to return a DataFrame from a separate, slower
implementation. Compared with that old implementation:
- **Aggregates are labelled with 8-connectivity.** The old code used `ndimage.label`'s
  default 4-connectivity, which split diagonally touching pieces into separate aggregates.
  The number and order of aggregates can therefore change.
- **`aspect_ratio` is the major/minor axis ratio**, as in the old `Aggs` class. It used to
  be the bounding-box length/width. `pp.pcm` with a non-simple `type` uses `aspect_ratio`.
- `perimeter`, `encl_*`, `sphericity` and `circularity` change as in the table above.

### Segmentation
- **`agg.seg_kmeans`:**
  - k-means is fitted on 200k sampled pixels (`n_init=10`), then refined on all pixels from
    those centres. Masks differ from the old version in 0.002–0.06 % of pixels, along
    aggregate boundaries (IoU 0.997).
  - `feature_set` is only returned with `keep_features=True`, to save about 50 MB per image.
- **`agg.seg_carboseg`** no longer reloads the module on every call. **`agg.seg_cnn`** is
  now an alias for it; it was previously referenced but undefined.

### Primary particles
- **`pp.edm_sbs`:**
  - The accumulated S curve is averaged over **aggregates**. It used to be divided by the
    number of images, which changes `dp_edm_tot`/`sg_edm_tot`: 25.0 → 51.5 nm on the
    sample set.
  - The trailing-comma bug that stored `dp_edm`/`sg_edm` as 1-tuples is fixed.
- **`pp.pcm`:**
  - Aggregates with a NaN pixel size now get `dp_pcm = NaN`, and aggregates whose PCF has
    a single point get `dp_pcm = da`. Both were previously left unset.
  - It no longer creates a `data/` folder.
  - Default options are found relative to the repo, not the working directory.
  - It iterates over `Aggs.index`, so filtered tables work.
- **`pp.hough_simple` / `pp.hough_kook2`** were ported from the obsolete list-of-dicts
  format and now work with `agg.Aggs`.

### Tools
- **`tools.loghist`:** the fit compares the pdf at the geometric bin centres with all bins.
  It used to use bin edges and drop a bin. It also ignores non-positive values.
- **`tools.pcf`:** uses `numpy.random.Generator` (pass `rng=` for reproducibility).
- **`tools.overlay_scale`:** the burned-in bar length is the largest 1/2/5 × 10ⁿ below
  `frac` of the width.
- **`tools.load_imgs`:**
  - Files are sorted by name and read in parallel threads.
  - With a `filenames` column, `pixsizes.csv` is matched by name.
- **`tools.enhance_contrast`** and **`tools.write_images`** no longer modify the input list
  in place.
- **Progress bars** (`tools.tqdm2`) write to stdout, like the `print` labels around them, so
  they stay in order in Jupyter/VS Code. The threadpoolctl "Intel OpenMP and LLVM OpenMP"
  warning from sklearn's KMeans is silenced in `agg.segment`.
- **`tools.read_images`** converts with PIL `'L'` (luminance) rather than taking the first
  RGB channel. This is the same for grayscale images.
- **Instance colours:** `tools.PALETTE` and `tools.PALETTE_RGB` now use the Okabe–Ito subset,
  so per-aggregate and per-particle colours differ from earlier figures. Use
  `colors='legacy'` for the old ones. Changed again in section 18.

### microSAM (`agg/microsam.py`)
`segment_usamy` returned instance label images whose **overlapping instances summed their
labels**, creating spurious labels. They are now int32 images where later instances
overwrite overlaps. With `return_instances=True` the tuple was also nested incorrectly. It
now returns `(binaries, records, labels)`.

---

## 6. Speed

Measured on this machine with the six 2240×1952 sample images (same inputs, before vs after):

| Step | Before | After | Notes |
|---|---|---|---|
| `agg.seg_kmeans` (6 images) | 136 s | **19 s** (47 s with `n_jobs=1`) | Background fit by linear least squares instead of `curve_fit` (identical output); subsampled k-means initialisation; vectorised loops; images in parallel threads. |
| `agg.seg_otsu` (6 images) | 112 s | **6.4 s** | Binary closing/opening with OpenCV (identical output); threads. |
| Aggregate analysis (52 aggregates) | 5.0 s (`analyze_binary`), 3.5 s (`Aggs`) | **0.7 s** | Vectorised moments; OpenCV contours, hull and enclosing circle. |
| `pp.pcm` (52 aggregates) | 42 s | **10 s** | FFT cross-correlation instead of the full pairwise-distance matrix; work on crops (identical output). |
| `pp.edm_sbs` (52 aggregates) | 33 s | **1.0 s** | Distance map on crops; vectorised opening curve (identical output). |
| `Aggs.get_binary` (all) | flood fill | direct label lookup | Exact and faster. |
| Plotting 6 images with masks | slow; per-contour patches | ~0.3 s per page | One `PathCollection` per panel; display downsampling. |

`seg_kmeans` and `seg_otsu` take `n_jobs` (default: up to 4 threads; `n_jobs=1` runs
serially).

---

## 7. Other bug fixes
- `imshow_binary0` crashed with `fast=True` and no mask; it also ignored `colors`.
- `write_binary` raised a `TypeError` when given pixel sizes and leaked one figure per image.
- `imshow_beside` never produced a side-by-side layout.
- `Aggs.imshow()` failed with no arguments; `f_text` was ignored.
- `Aggs.get_binary` used 4-connected flood fill (losing diagonal pieces), merged touching
  `imgs_labeled` instances, and broke after filtering the table.
- `detect_footer_scale` could not reach its black-footer fallback.
- `seg_otsu` failed when `pixsizes` was a numpy array.
- `main_usamy.py` used `plt` without importing it and called `pp.seg_usamy` from an empty
  package.
- `main_carboseg.py` called a non-existent `agg.carboseg.seg_cnn`.

## 8. Not changed
- The PCM normalisation term (`d_denominator` uses `row - d_max + 3` while the disk is
  centred at `d_max + 3`) is unchanged, to keep PCM values identical. It may be worth
  reviewing.
- The skimage entropy filter (about 2.5 s per image) remains the main cost in `seg_kmeans`.
  It is now hidden by threading across images.

---

## 9. Package (`atems`), return types and legacy module

### 9.1 Regression tests
`tests/` holds a pytest suite (`pytest`, or `pytest -m "not slow"` for the ~1 min subset)
that compares loading, k-means/Otsu masks, the `Aggs` table, PCM (v1.s, v1.g) and EDM-SBS
with reference data in `tests/reference/`. The reference data were generated with
`tests/make_reference.py` from the code at commit `1ab3099`, before the changes below, so
the changes below are checked to leave computed values unchanged.

### 9.2 Installable package
| Before | After |
|---|---|
| `tools/`, `agg/`, `pp/`, `det/`, `dm_lib/` at the repo root | `src/atems/tools`, `src/atems/agg`, ... |
| `config/*.json`, `config/usamy.yaml`, `config_usamy.py` | `src/atems/config/`, `atems.config_usamy` |
| `import tools, agg, pp` (works only from the repo root) | `from atems import tools, agg, pp` (anywhere, after `pip install -e .`) |
| `tools.plot._as_list`, `tools.plot._per_image` used by `agg` | `atems.utils.as_list`, `atems.utils.per_image` (old names kept) |

- `pyproject.toml` added; `environment.yml` now installs the package (`pip install --no-deps -e .`).
- **The old top-level imports are gone** (`import tools`, `import pp.pp as pp`,
  `import config_usamy as config`, ...). Use `from atems.legacy import tools, agg, pp` for
  the old signatures (section 9.4), or `from atems import ...`. The local `main_x_*`,
  `main_test_*`, `working/` and `archive/` scripts were switched to `atems.legacy`. (Root
  shim files that aliased the old names existed briefly and were removed.)
- **Model files**: `atems.paths.MODEL_DIR` is `ATEMS_MODEL_DIR` (or the previous
  `MODEL_DIR`) if set, else `models/` at the repo root. Bug fixes:
  - setting `MODEL_DIR` previously raised a `TypeError` (string `/` path);
  - the MicroSAM-seg and YOLO paths used Windows-only `\\` separators;
  - carboseg looked for the ONNX file in `agg/models/` instead of `models/`.
    `agg.carboseg.Classifier` now accepts `checkpoint_path` and raises a clear error if
    the file is missing.
- **Tesseract**: the executable is taken from `TESSERACT_CMD`, else the default Windows
  install path if it exists, else `tesseract` on the PATH (previously always the Windows path).
- **Progress bars** fall back to `#` when the output stream cannot encode `█`. Previously
  they raised `UnicodeEncodeError` when output was redirected on Windows.

### 9.3 Consistent return types
Computed values are unchanged (checked by the regression tests); only the containers differ.

**Segmentation returns `agg.SegResult`.** Its fields are `.binary` (list of masks),
`.labeled` (instance label images or `None`), `.detections` (YOLO dicts or `None`), `.extra`
(dict) and `.method`. `seg[i]` is `seg.binary[i]`. `agg.Aggs(seg, ...)` and
`tools.show(imgs, seg)` accept it directly and use `.labeled` when present.

| Call | Before | After |
|---|---|---|
| `agg.seg_kmeans` | `(binary, kmeans, features)` | `.binary`, `.extra['kmeans']`, `.extra['features']` (with `keep_features=True`) |
| `agg.seg_otsu` | list, or a bare mask for one image | `.binary` (always a list) |
| `agg.seg_carboseg`, `seg_sam2`, `seg_circles` | list | `.binary` |
| `agg.seg_microsam` | list, or `(list, records)` | `.binary`, `.labeled`, `.extra['records']` (with `return_instances=True`) |
| `agg.seg_usamy` | 2–4-tuple depending on `return_instances`/`return_detections` | `.binary`, `.labeled`, `.detections`, `.extra['records']` |
| `pp.seg_usamy` | 1–3 values depending on `return_particles`/`return_detections` | `.binary`, `.detections`, `.extra['particles']` (always; see section 13) |

Unpacking a `SegResult` like the old tuples raises a `TypeError` instead of silently
unpacking the list of masks. `return_detections` is no longer needed (later removed, see
section 13).
`pp.seg_usamy(aggregate_masks=...)` also accepts a `SegResult` or an `Aggs`.

**Loaders return `tools.ImageSet`,** a named tuple `(imgs, pixsizes, fnames)`, so
`imgs, pixsizes, fns = tools.load_imgs(...)` is unchanged.
- `load_imgs(..., detect=False)` previously returned a bare list. It now returns an
  `ImageSet` with NaN pixel sizes; use `.imgs` (or `[0]`) for the list.
- `pixsizes` is now always a float numpy array (previously a list from `load_imgs`).

**`pp` methods return a new `Aggs`; the input is not modified.** This fixes results on a
filtered table (`pp.pcm(aggs[aggs.da > 50])`) silently not reaching the full table. Write
`aggs = pp.pcm(aggs)`.
- `pp.edm_sbs` returns only the `Aggs`, previously `(Aggs, dp_bin, S, S_fit)`. The
  accumulated curve and its fit are in `aggs.meta['edm_sbs']` (keys `dp_bin`, `S`,
  `S_fit`, `dp`, `sg`). This replaces the `dp_edm_tot`/`sg_edm_tot` columns, which were
  set on the first row only.
- `pp.hough_kook2` returns only the `Aggs`, previously `(Aggs, centers, radii)` of the
  last image. The circles of every image are in `aggs.meta['kook'][img_id]`.

**New on `Aggs`:**
- `aggs.copy()` and `aggs.assign(col=values)` both return a new `Aggs`; the image data is
  shared.
- `aggs.meta` is a dict for results that aren't per-aggregate. It is copied with the table
  and kept by `save`/`load`. Older pickles get an empty `meta`.
- Filtering (`aggs[...]`, `query`, `sort`, `by_image`) now gives the new `Aggs` its own
  copy of the table. Adding a column to a filtered `Aggs` previously raised pandas'
  `SettingWithCopyWarning`.

### 9.4 `atems.legacy`: old names and signatures
Old names and call styles now live in `atems.legacy`, which keeps the main modules
limited to the current API. `from atems.legacy import tools, agg, pp` gives views of the
`atems` modules with the old behaviour restored:

| Module | Restored |
|---|---|
| `legacy.tools` | `imshow`, `imshow0`, `imshow2`, `imshow_binary`, `imshow_binary0`, `imshow_binary2`, `imshow_beside`, `imshow_yolo`, `imshow_usamy_pp`, `imshow_usamy_combined`, `imshow_agg`, `load_dm3`, `_rgb`; `load_imgs(detect=False)` returns a list |
| `legacy.agg` | `seg_*` return the old tuples/lists; `seg_cnn`, `analyze_binary`, `compute_iou_matrix`; DataFrame helpers `get_binary`, `crop`, `autocrop`, `crop_agg`, `imshow`, `match`, `overlap` |
| `legacy.pp` | `pcm`, `edm_sbs`, `hough_simple`, `hough_kook2` modify the `Aggs` in place and return the old values (`edm_sbs` → `(Aggs, dp_bin, S, S_fit)` with `dp_edm_tot`/`sg_edm_tot`; `hough_kook2` → `(Aggs, centers, radii)`); `seg_usamy` returns the old tuples |

- **Old scripts need one changed line:** `import tools, agg, pp` (or
  `import agg, pp.pp as pp`) becomes `from atems.legacy import tools, agg, pp`, and
  `import config_usamy as config` becomes `from atems import config_usamy as config`.
  Classes and submodules (`agg.Aggs`, `tools.progress`, ...) are the real `atems` ones.
- The old `Aggs` method names (`get_binary`, `get_crop`, `get_objects_by_image`,
  `imshow`, `imshow1`) still work on every `Aggs`. They are defined in
  `atems.legacy._aggs_methods` and mixed into `Aggs`.
- `atems.pp` still accepts the DataFrame-based Aggs of earlier versions (with
  `imgs_binary`); the DataFrame mask helper is in `atems.legacy.agg`.
- To retire the legacy layer: move scripts to `from atems import ...` and the new return
  types, then delete `src/atems/legacy/` and the `LegacyAggsMixin` base of `Aggs`.

---

## 10. Static figures and the browser viewer

Plotting and browsing are now separate tools.

### Static figures: `tools.show`, `Aggs.show`, `Aggs.gallery` → `tools.Grid`
- One ordinary matplotlib figure with one panel per item. There is no paging, slider, ipywidgets
  or GUI key and mouse handling.
- At most **20 panels** (`tools.DEFAULTS['max_panels']`). Pass `max_panels=` for one call or
  `tools.set_plot_defaults(max_panels=30)` for the session. Choose items with `idx=` (or
  `img_ids=` for `Aggs.show`). With more items, the first 20 are drawn and a message
  points to the viewer.
- The returned `Grid` has `.fig`, `.axes`, `.items`, `.render(items=...)` and
  `.save(path, items=...)`. Saving re-renders at full resolution, with vector
  annotations in PDF/SVG.
- Removed: `Browser`, `per_page`, `gallery_per_page`, `page`, `interactive`, `.next()`,
  `.prev()`, `.goto()`, `.save_pages()` and `.open()`. The legacy `imshow*` wrappers ignore
  `per_page`. `ipywidgets` is no longer used.
- **Aggregate outline with instances.** When `instances=` (e.g. uSAMY primary particles) are
  drawn, the masks/labels now default to black (`tools.plot.INSTANCE_MASK_COLOR`) instead of
  pink or the label palette, as in the viewer's Primaries mode. An explicit `color=`,
  `colors=` or `values=` still wins.

### Browser viewer: `atems.view(...)`, `Aggs.view()` (`atems.viewer`)
A local web page served from a background thread, for scrolling through many images quickly.

```python
viewer = atems.view(imgs, seg, pixsizes=pixsizes, names=fns)  # or atems.view(tools.load_imgs(...), seg)
viewer = aggs.view()            # colour per aggregate; aggs[aggs.da > 50].view() masks only those
viewer.show()                   # embed in the notebook (IFrame), or open viewer.url
viewer.flagged_indices          # flagged images (img_id for aggs.view)
bad = viewer.wait()             # block until the page is closed, then stop (scripts)
viewer.stop()
```

- **Inputs.** Images can be arrays or file paths (TIFF/PNG/JPG/NPY, any dtype). Masks can be
  arrays, paths, `None` or a `SegResult`. Binary masks are drawn in one colour and label
  images with one colour per label. Pixel sizes give a scale bar that adapts to the zoom
  (1/2/5 × 10ⁿ).
- **Keys.** `←/→` navigate (with `Shift`, the next flagged image), `g` jumps, `f` flags,
  `m` toggles the mask, `[ ]` change the fill opacity, `o` toggles the mask outlines (with an
  opacity slider), `s` toggles the scale bar, the mouse
  wheel zooms and dragging pans (full resolution loads when zoomed in), `l` locks the view
  across images, `t` toggles the thumbnail strip, and `?` shows help.
- **Primary particles.** `aggs.view(primaries=...)` adds a *Shade: Aggregates | Primaries*
  toggle (`p`). In Primaries mode the aggregate fill is hidden, the primary particles are
  filled and outlined in one colour each, and the aggregate outline turns black.
  Only particles centred inside an aggregate of the table are shown, so filtering the
  `Aggs` filters them too. The fill and outline sliders apply to whichever is shaded.
  Sources: `'kook'` (`pp.hough_kook2`, from `aggs.meta['kook']`), `'hough_simple'`,
  `'usamy'` (`pp.usamy`, section 13), a uSAMY
  `SegResult` from `pp.seg_usamy` (overlapping particles stay
  separate), or a per-image list of `(centers, radii)`, uSAMY records or label images. A dict
  `{'Hough': 'kook', 'uSAMY': seg_pp}` adds a method menu (`Shift+P` cycles). The particles
  are sent as small JSON (circles or contour paths in image pixels) and drawn as SVG, with
  outlines a constant ~1.5 screen px wide at any zoom. `atems.view(..., primaries=...)`
  accepts the same per-image sources.
- **`pp.hough_simple`** now also stores its circles in image coordinates,
  `aggs.meta['hough_simple'][img_id] = (centers, radii)` (as `hough_kook2`). `dp_hough_simple`
  is unchanged.
- **Speed.** Images are converted to ~1000 px JPEG previews and palette-PNG masks on demand,
  cached on disk (`%TEMP%/atems_viewer_cache`, cleared with `atems.viewer.clear_cache()`),
  and pre-warmed in a thread pool. Neighbouring images are prefetched.
- **Flags** are saved at once to `flags.json`: next to the image files if known, else in the
  working directory, or at `flags_path=`.
- It uses the standard library only (`http.server`), listening on 127.0.0.1 from port 8765,
  or the next free port.
- **`wait()` ignores stale pages.** Pages send the server's token with hello/ping/bye, so a tab
  left open from an earlier viewer on the same port no longer keeps `wait()` from returning.

### Saving a workspace: `tools.save_workspace` / `tools.load_workspace`
Save named results to one compressed file and get them back by name:

```python
tools.save_workspace('out/run1.pkl.gz', aggs=aggs, seg=seg, seg_pp=seg_pp,
                     pixsizes=pixsizes, fns=fns)
ws = tools.load_workspace('out/run1.pkl.gz')     # dict: ws['aggs'], ws['seg_pp'], ...
globals().update(ws)                              # or restore the variable names
```

- Saves anything picklable: `Aggs` (with `meta`), `SegResult` (with particle records),
  `ImageSet`, arrays, DataFrames, dicts.
- `images=False` drops the images held by `Aggs` and `ImageSet` objects, keeping labels,
  tables and meta. For the six sample images: 20.5 MB → 0.3 MB. `aggs.show()` and
  `aggs.view()` still work but draw the masks without the TEM image. Leave a separate `imgs`
  list out yourself.
- Gzip pickle (level 3), written atomically. The file records the atems version and the save
  time, and loading prints a note if the version differs. Only load files from a trusted
  source. Unlike `load_data` (a plain pickle that returns a tuple in save order), it returns
  a dict.
- `*.pkl.gz` is now in `.gitignore`.

### Imaging settings from DM files: `tools.load_dm_meta(fd)`
`load_dm` keeps only the pixel size. `load_dm_meta` reads the other DM3/DM4 tags into a
table, one row per file, in the same order as `load_dm(fd, n)`:

```python
imgs, pixsizes, fns = tools.load_dm(fd)
info = tools.load_dm_meta(fd)                 # or a file / list of files
aggs.meta['images'] = info                    # keep it with the results
aggs.df.join(info[['voltage_kV', 'mag']], on='img_id')
```

- Columns: `fname`, `pixsize` (nm/px), `width`, `height`, `voltage_kV`, `mag` (indicated),
  `mag_actual`, `mode`, `illumination`, `microscope`, `camera`, `exposure_s`, `binning`, `date`,
  `time` (DigitalMicrograph's own strings; the date was day/month in the sample files),
  `acquired_utc` (from the epoch tag), `operator`, `specimen`. Missing tags give None/NaN.
- `extra={'cs_mm': 'Microscope Info.Cs(mm)'}` adds any tag by the end of its path;
  `tags=True` also returns every file's full tag dict. The tag paths are in
  `tools.DM_META_TAGS`. They are matched on their ending, so the DM3 reader's
  `root.ImageList.1...` keys and ncempy's DM4 keys both work.
- Checked on DM3 files from a Hitachi H7700 with an Orius camera. DM4 is untested, because
  ncempy is not installed here.

---

## 11. MicroSAM weights-only checkpoints

The MicroSAM models (`MSAM_512_V2.pt`, its `.safe.pt` copy and `MSAM_PP_V1.pt`) are full
torch_em training checkpoints. Besides the weights, they pickle the trainer setup, including
the training datasets. Loading them with `weights_only=False` rebuilt those datasets, which
printed `UserWarning: SegmentationDataset could not be deserialized because of missing
D:/TEM Image Processing/...`. It could also run arbitrary code from the file.

- **`atems.agg.microsam.convert_checkpoint(src, dst=None)`** saves only `model_state` and
  `decoder_state` to `<stem>.weights.pt` (413 MB instead of 1.24 GB). Run it once per
  checkpoint, and only on files from a trusted source. The weights are bit-identical to the
  originals (verified for all three files).
- **`MicroSAM`** loads via `load_weights()`, which calls `torch.load(..., weights_only=True)`. The
  warning cannot occur. A full training checkpoint now raises a `ValueError` that points to
  `convert_checkpoint`.
- The defaults are now `MicroSAM-seg/PyTorch/MSAM_512_V2.weights.pt` (`agg.seg_usamy`) and
  `MicroSAM-pp/PyTorch/MSAM_PP_V1.weights.pt` (`pp.seg_usamy`).
- `models/` is not in git. On a new machine, run the conversion once:

```python
from atems.agg.microsam import convert_checkpoint
convert_checkpoint('models/MicroSAM-seg/Pytorch/MSAM_512_V2.pt')
convert_checkpoint('models/MicroSAM-pp/Pytorch/MSAM_PP_V1.pt')
```

- `StandaloneMicroSAM` loads through micro_sam's own loader and is unchanged. Its checkpoint
  is not yet in `models/`. When it is added, convert it the same way: the output keeps
  `decoder_state`, which micro_sam needs.

---

## 12. YOLO detection: `atems.det` → `atems.detect`

The `det` package (`det/__init__.py`, `det/det.py` wrappers, `det/yolo.py`) is now one
module, `atems/detect.py`.

| Before | Now |
|---|---|
| `from atems import det`; `det.detect_yolo(imgs)` | `from atems import detect`; `detect.detect_yolo(imgs)` |
| `det.detect_usamy_seg`, `det.detect_usamy_pp` | `detect.detect_usamy_seg`, `detect.detect_usamy_pp` (same arguments) |
| `atems.det.yolo.Detector` | `atems.detect.Detector` |
| default model names inside `Detector.__init__` | `detect.MODEL_FILES` (`detectV9.onnx`, `ppdetectV4.onnx`, under `MODEL_DIR`) |

- No alias for `atems.det` is kept; only `agg.seg_usamy` and `pp.seg_usamy` used it.
- `onnxruntime` is imported when a `Detector` is created, so `import atems.detect` works
  without it (it is an optional `ml` dependency).
- The code was condensed (541 → ~240 lines). Detections are identical to before (boxes,
  classes, confidences, names and dtypes, checked on the sample images with both models).
  An image with an unsupported shape now raises a `ValueError` instead of an
  `UnboundLocalError`.
- The stale `det/config/README.me` (models are loaded from `MODEL_DIR`, not that folder) was
  removed.

## 13. uSAMY primary particles per aggregate: `pp.usamy`

`pp.seg_usamy` measures each primary particle but does not link it to an aggregate, so scripts
had to match and average the particles themselves. `pp.usamy` now works like the other `pp`
methods: it takes an `Aggs` and returns a new one with per-aggregate columns, keeping the
particles in `aggs.meta` (as `pp.hough_kook2` keeps its circles).

```python
seg  = agg.seg_usamy(imgs, pixsizes, yolo_opts=config.YOLO, device=config.DEVICE, **config.USAMY)
aggs = agg.Aggs(seg, pixsizes, imgs, fns)
aggs = pp.usamy(aggs, yolo_opts=config.PP_YOLO, device=config.DEVICE, **config.USAMY_PP)
aggs.view(primaries='usamy')
tools.save_workspace(fn, aggs=aggs)                 # particles are saved with aggs

aggs = pp.usamy(aggs, ws['seg_pp'])                 # older workspaces: attach a saved seg_pp
```

- **Columns:** `dp_usamy` (mean area-equivalent diameter, nm), `dp_std_usamy`, `n_pp_usamy`,
  and `dp` (= `dp_usamy`, as for the other methods). `min_n=` sets the minimum number of
  particles for `dp_usamy`. Re-running replaces the columns.
- **`aggs.meta`:** `'usamy'` = `{img_id: particle records}` (the viewer source),
  `'usamy_particles'` = a table with one row per accepted particle (`img_id`, `record`,
  `label`, `agg_id`, `cx`, `cy`, `area_px`, `dp_px`, `area`, `dp`, ...), and
  `'usamy_detections'` = `{img_id: PP detections}` (pass back as `detections=` to re-run SAM
  without YOLO).
- **Assignment:** a particle belongs to the aggregate whose label is under its mask centroid,
  the same rule the viewer uses. Particles on background or on an aggregate not in the table
  get `agg_id = -1`.
- **Which particles are segmented:** only detections centred inside aggregates of the table
  passed in, and only on images that still have aggregates. Previously the filter used
  `seg.binary`, which includes aggregates that `Aggs` later drops, so this is faster. Filtering
  first (`pp.usamy(aggs[aggs.da > 50])`) is faster again but skips the dropped aggregates.
- **Diameters** use `aggs.pixsizes`; they match the records' `dp_nm` when the pixel sizes are
  the same.
- The building blocks are public: `pp.assign_particles(aggs, particles)` (the particle table)
  and `pp.summarize_particles(aggs, table, name='usamy', min_n=1)` (the columns).
- `aggs.view(primaries='usamy')` reads `aggs.meta['usamy']`. A `SegResult` still works.
- `pp.seg_usamy` remains the low-level step (images in, `SegResult` out), e.g. for
  `tools.show(..., instances=...)` without an `Aggs`.
- Tests: `tests/test_pp_usamy.py` (synthetic records and a fake segmenter; no models).

**Removed flags** (the `atems.legacy` versions keep them):
- `pp.seg_usamy(return_particles=...)` and `usamy_pp.segment(return_particles=...)`: particle
  records are always returned in `.extra['particles']` (each mask is a small local crop).
- `pp.seg_usamy(return_detections=...)` and `agg.seg_usamy(return_detections=...)`: they were
  already ignored; detections are always in `.detections`. Passing them now raises a
  `TypeError`.

**One converter for per-image inputs:** `atems.utils.by_img_id` turns a `SegResult` with
particles, a list per image or `{img_id: entry}` into `{img_id: entry}`. `pp.usamy`,
`pp.assign_particles`, `Aggs.view` and `atems.view` all use it, so `primaries=` now also
accepts `{img_id: entry}`.

## 14. YOLO classes in the aggregate table

The YOLO class of each aggregate used to be lost. `seg.labeled` held only instance numbers, and
`Aggs` renumbers them, so the only route back was `aggs.match_detections(...)` (bounding-box IoU,
approximate). The class now travels with the label:

```python
seg  = agg.seg_usamy(imgs, pixsizes, ...)
aggs = agg.Aggs(seg, pixsizes, imgs, fns)
aggs[['label', 'class_name', 'yolo_confidence']]
aggs[aggs.class_name == 'aggregate']                # use the model's class names
```

- **`seg.extra['classes']`** (always, from `seg_usamy`): per image, `{label: {'class_id',
  'class_name', 'yolo_confidence'}}` for each label in `seg.labeled`. (Later replaced by the
  table `seg.info`, see section 16.2.)
- **New columns** `class_id`, `class_name`, `yolo_confidence`, appended after the usual ones
  when `Aggs` is built from such a `SegResult`. Other inputs (binary masks, label images,
  other `seg_*`) give the same table as before, without these columns.
- **Records:** with `return_instances=True`, each record also has `label` (its value in
  `seg.labeled`, 0 if its mask is empty).
- `microsam.segment_usamy` numbers instances with a counter instead of `labeled.max() + 1`, which
  could reuse a number after an instance was completely covered by a later one. Otherwise the
  label images are unchanged. It has a new `return_classes=` flag.
- `aggs.match_detections` (and `agg.match_detects_to_aggs`) is for an `Aggs` built without
  classes (binary masks, label images, other `seg_*`). On an `Aggs` that already has the exact
  classes from `seg_usamy`, it would replace them with approximate box matches (`None` where
  no box matches), so it now raises a `ValueError`. `overwrite=True` does it anyway and drops
  `class_id` and `yolo_confidence`, so the table doesn't mix exact and matched values.
- Test: `test_aggs_yolo_classes` in `tests/test_pp_usamy.py`.

## 15. `pp.hough_kook2`: `Pp_kook` column → `n_pp_kook`

`hough_kook2` stored a dict per aggregate in an object column `Pp_kook` (circle centres, radii,
`dp`, `dpm`, `dpg`, `sg`, `Np`). That broke the `Aggs` rule of scalar columns only, and the
circles were also stored in `aggs.meta['kook']`.

- **Removed:** the `Pp_kook` column.
- **Added:** `n_pp_kook`, the number of circles centred inside each aggregate (the old `Np`).
- **Unchanged:** `dp_kook` (the old `dpg`), `dp`, and `aggs.meta['kook']`.
- **The old dict** for one aggregate is `pp.kook_stats(aggs, aa, *aggs.meta['kook'][img_id])`.
- **`atems.legacy.pp.hough_kook2`** rebuilds `Pp_kook` from `meta['kook']`, so the old
  scripts get the same column as before.
- `dpm` (arithmetic mean) and `sg` are no longer columns. `sg` was `log(std(dp))`, not a
  geometric standard deviation.
- Test: `test_hough_kook2_scalar_columns` in `tests/test_viewer.py` (slow).

## 16. Data model: linked tables, stable IDs, lazy loading

See the README section *Data structures* for the resulting model. Tests:
`tests/test_data_model.py`.

### 16.1 Aggregate records store cropped masks

With `return_instances=True`, `agg.seg_usamy` and `agg.seg_microsam` records used to hold a
full-size boolean mask per instance (100 images × 30 instances × 4 MP ≈ 12 GB). Each record
now holds the mask cropped to its extent, `'mask'` + `'crop_box'` `[x1, y1, x2, y2]`, the
same format as the primary-particle records. `utils.paste_mask(mask, crop_box, shape)`
restores the full size (`utils.crop_mask` is the inverse). Rejected instances have
`mask=None`. The `atems.legacy.agg` wrappers still return full-size masks.

### 16.2 One output format for every segmenter

Every `seg_*` returns a `SegResult` with the same interface:

| Attribute | Content |
|---|---|
| `labeled` | instance label images. Given by `seg_usamy` and `seg_microsam`; for the binary methods, the 8-connected components of `binary`, computed per image on access |
| `binary` | bool masks; `labeled > 0` when the method gave labels (no longer stored twice) |
| `instances` | DataFrame, one row per instance: `img_id`, `label`, `area_px`, `x1`, `y1`, `x2`, `y2`, plus `info` |
| `info` | the method's per-instance columns, or `None`. `seg_usamy`: `class_id`, `class_name`, `yolo_confidence`, `sam_predicted_iou`, `nmm_group_size`; `seg_microsam`: `instance_id` |
| `is_instance` | `True` if the method gave instance labels |

- **`Aggs` uses one path for every input:** label images, plus `info` joined on the input
  label. The aggregate classes of section 14 now come from `seg.info` (replacing
  `seg.extra['classes']`), and every `info` column is added, so `Aggs` from `seg_usamy` also
  has `sam_predicted_iou` and `nmm_group_size`. Tables from binary masks are identical to
  before (regression tests unchanged).
- `SegResult(binary=None, labeled=None, detections=None, extra=None, method='', info=None)`:
  give either masks or labels. `SegResult(masks)` works as before.
- `microsam.segment_usamy` returns `(labeled, rows, records)`; `return_classes` was removed.
- `SegResult`s pickled by earlier versions (e.g. in workspaces) still load; their
  `extra['classes']` becomes `info`.

### 16.3 Linked tables with stable keys

An `Aggs` is now a set of tables that link through stable keys, never through list
positions, so rows stay matched after filtering, concatenating, saving and loading:

| Table | One row per | Key | Notes |
|---|---|---|---|
| `aggs.images` | image | `image_id` | `fname`, `pixsize`, `height`, `width`, `status` (`'ok'` or why the image was rejected); index = `img_id` |
| `aggs.df` | aggregate | (`image_id`, `label`) | new column `image_id` |
| `aggs.primaries` | primary particle, all methods | (`image_id`, `pp_id`) | `pp_id` like `'usamy:12'`; `label` = aggregate under the centre (0 = background); `cx`, `cy`, `dp_px`, `dp`, `shape` (`'circle'`/`'mask'`), `det_id` |
| `aggs.detections` | YOLO box | (`image_id`, `det_id`) | `kind` `'aggregate'` (from `seg_usamy`) or `'primary'` (from `pp.usamy`) |

- `image_id` is the file stem (relative path if stems repeat; `img_0000` without file
  names). `img_id` stays the position in `labels`/`imgs`. `aggs.img_id_of(image_id)` maps back.
- `aggs.pixsizes` and `aggs.fnames` are now read-only views of `aggs.images`.
- **Primaries moved out of `meta`.** `pp.hough_kook2`, `pp.hough_simple` and `pp.usamy`
  write their particles to `aggs.primaries` (uSAMY masks in `aggs.pp_masks`
  `{image_id: {pp_id: mask}}`). `meta['kook']`, `meta['hough_simple']`, `meta['usamy']`,
  `meta['usamy_particles']` and `meta['usamy_detections']` are gone.
  - `aggs.particles(method, cols=[...])` joins particles to the aggregates of this table
    (column `id`), replacing `pp.assign_particles` / `meta['usamy_particles']`.
  - `pp.summarize_primaries(aggs, method, stat='mean'|'gmean', min_n=1)` adds `dp_<m>`,
    `dp_std_<m>`, `n_pp_<m>` for any method, replacing `pp.summarize_particles`. Kook
    uses the geometric mean (`dp_kook` values unchanged); `hough_simple` now also adds
    `dp_std_hough_simple` and `n_pp_hough_simple`. It no longer accepts legacy DataFrame
    tables or `imgs_binary` (nothing used them).
  - `aggs.primary_shapes(method)` gives `{img_id: (centers, radii) or records}` for
    `tools.show(..., instances=)`; `aggs.view(primaries='usamy')` reads the table.
  - `pp.usamy(aggs, detections=aggs.detections)` reuses stored PP boxes. Reused
    detections keep their original indices (`det_id`), so particle → box links are stable.
  - `pp.kook_stats` moved to `atems.legacy.pp` (used for the legacy `Pp_kook`).
- **`aggs.match_detections(detections=None)`** (and
  `agg.match_detects_to_aggs(aggs, detections=None, ...)`, arguments reordered) now returns a
  new Aggs instead of changing the table in place. It matches boxes within each image by
  `image_id` and adds `det_id`, `class_id`, `class_name`, `yolo_confidence` and `match_iou`
  (NaN if unmatched). The boxes are stored in `aggs.detections` (kind `'aggregate'`), so a
  later call without arguments re-matches against them. The per-image details it used to
  return (IoU matrices, overlapping matches) were dropped. The `seg_usamy` guard is kept;
  re-matching a matched Aggs is allowed.
- Detections without class ids now get `class_id` NaN (previously 0).
- `Aggs.concat([a, b], keys=['run1', 'run2'])` combines Aggs (image ids prefixed by the
  keys; repeated image ids are refused).
- `aggs.add_image_columns(tools.load_dm_meta(fd))` adds imaging settings to `aggs.images`,
  matched on file name (replaces the suggested `aggs.meta['images']`).
- Aggs pickled by earlier versions still load: the tables are built and the old `meta`
  entries are moved into `primaries` / `detections`.

### 16.4 Project folders and lazy loading

- **`aggs.save_dir(path, images=False)` / `Aggs.load_dir(path, lazy=True, image_dir=None)`**
  save an Aggs as portable files (`agg/store.py`): `manifest.json` (format and atems
  version, `meta` as JSON), `images.csv`, `aggregates.csv`, `primaries.csv`,
  `detections.csv`, `labels/NNNNN.png`, `pp_masks/NNNNN.npz`, and `images/NNNNN.png` with
  `images=True`. Files are numbered by `img_id`. CSV is used because pyarrow is not
  installed. The tables open in any tool, and nothing is unpickled. A 73-image uSAMY case is
  1 MB and loads in under 1 s.
  - Source images are not copied by default. `images.path` stores each one relative to
    their common folder (the image root). `manifest.json` records that root twice:
    as an absolute path, and relative to the project folder.
  - On load, images are searched under the first root that has all of them:
    1. `load_dir(..., image_dir=)`;
    2. the root relative to the project folder (still valid if the project and data move
       together, or for another user with the same layout, e.g. a shared Dropbox);
    3. the absolute root.

    Under a root, a file is looked up by its relative path, then by its name alone, so a
    flat folder of the images also works.
  - `save_dir(..., image_dir=)` tells it where the files are when the fnames are bare
    names (e.g. from `load_dm`).
  - Images read from source are cropped to the label size, so footers cut by
    `detect=True` stay cut. DM files are scaled as in `load_dm`.
  - `aggs.save` / `save_workspace` (pickle) are unchanged.
- **Lazy loading:** `Aggs.load_dir` (default), `tools.load_imgs(..., lazy=True)` and
  `tools.load_dm(..., lazy=True)` return images as a `utils.LazyList`. A `LazyList` reads
  each item on first use and keeps the last few (labels 16, images 4). It works anywhere a
  list of images does, and pickles as its file paths. `load_dm(lazy=True)` reads only the
  calibration up front. `load_imgs(lazy=True, detect=True)` needs `pixsizes.csv` (footer
  OCR reads every image). `tools.read_image(path, shape=None)` reads one image as the
  loaders do.
- Missing text in the tables is NaN (pandas' convention) in memory and after loading;
  `aggs.fnames` still gives `None` for unknown names.

---

## 17. `seg_usamy`: overlapping SAM masks are merged

YOLO sometimes puts a second box on a lobe of an aggregate. Both boxes survive NMM when
they differ in size or the small box sticks out of the large one. SAM then returns two
overlapping masks. Previously the later mask overwrote the earlier one where they
overlapped, so one aggregate was split into two labels. One label could also be left as a
fragment of its mask: in `Case4_D8_007` with `detectV9`, 62% of one mask was overwritten
and only 38% was measured.

- **Changed values.** `microsam.segment_usamy` (and so `agg.seg_usamy`) now gives one label
  to the union of masks that share at least `merge_mask_overlap` of the smaller mask (new
  option, default `0.5`, also in `config/usamy.yaml`; `None` restores the old behaviour).
  Merging is transitive, and smaller overlaps are still resolved by order. Labels are
  numbered in order of the first box in each group, so images without merges get the same
  labels as before.
- **The row of a merged aggregate** (class, YOLO confidence, SAM score) is that of the member
  with the largest mask. A new info column, **`n_merged`**, counts the members (1 = not
  merged, 0 in records of rejected prompts). It becomes a column of `aggs.df`.
- **Records** (`return_instances=True`): that member's record holds the union mask. The
  other members keep their own mask, with `status='merged'` and the shared `label`, so
  plotting and table code skip them like other non-accepted records.
- `microsam.merge_groups(masks, threshold)` returns the groups. It is used by
  `segment_usamy` and can be used on its own.

---

## 18. One label palette for figures and the viewer

The static figures used a five-colour Okabe–Ito subset; the viewer used red for binary
masks, 255 bright golden-ratio hues for labels and another set of hues for primaries. Both
now use one 10-colour palette, defined once in `tools/colors.py`:

| | | | | | | | | | |
|---|---|---|---|---|---|---|---|---|---|
| `#F0388C` pink | `#1E90FF` blue | `#2ECC71` green | `#A24DE8` violet | `#FF7A2F` orange | `#22C7D6` cyan | `#C0D640` lime | `#3F4FC4` indigo | `#14A08A` teal | `#D7263D` red |

- **The colours** are brighter than Okabe–Ito but less neon than the old viewer hues. Every
  pair differs by CIEDE2000 ≥ 17 (the Okabe–Ito subset had 15), consecutive labels by ≥ 18,
  and every colour by ≥ 20 from the black Rg, amber da and white dp annotations. With 10
  colours the palette is not fully colourblind-safe: with deuteranopia, blue/violet and
  pink/teal look alike. `colors='okabe_ito'` remains for that.
- **Figures change colour.** `tools.PALETTE` and `tools.PALETTE_RGB` hold the new colours.
  Binary masks use the first one: `tools.MASK_COLOR` is `'#F0388C'` (was `(1, 0, 0.5)`),
  `tools.MASK_RGB` is `(240, 56, 140)` (was `(255, 0, 128)`). The previous palette is
  `colors='okabe_ito_subset'`.
- **The viewer** colours label `k` with `PALETTE[(k - 1) % 10]`, as the figures do (index
  images now cycle over 250 labels, not 255, so the colours stay in step), binary masks pink
  and primaries with the palette after its first colour, as `tools.add_instances` does. The
  mask cache keys include a hash of the palette, so masks cached with the old colours are
  not reused.
- `tests/test_viewer.py` checks that the Python palette, the viewer's PNG palette and the
  list in `static/index.html` agree.

---

## 19. da / dp circles in the viewer

`aggs.view()` now draws circles on each aggregate, as `aggs.show()` does: da amber, dp
black and, on request, Rg black and dashed (thinner). They are centred on the aggregate centroid
(`cx`, `cy`), with the same radii as the static plots (`da / 2`, `dp / 2`, `Rg`, converted
to pixels).

- `aggs.view(circles=('da', 'dp'), dp_type='')`: `circles` takes any of `'da'`, `'dp'` and
  `'Rg'`, or `None` for no circles. `dp_type='pcm'` takes dp from `dp_pcm`, as in
  `aggs.show`. If the dp column is missing (no pp method has run), only da is drawn.
- In the page, the **Circles** chip (key `c`) toggles them, and a legend at the top left
  lists the circles drawn. They are SVG with a constant screen width at every zoom, and
  they do not depend on the mask, fill or outline settings.
- `atems.view(..., circles=)` takes one list per image of records `{x, y, da, dp, Rg}`
  (pixels; keys optional). They come from the new endpoint `GET /circ/{i}`, and `/index`
  has a `circ` flag per image.
- **dp circles are black** (were white) in the static figures too: `tools.ANNOT['dp']` is
  `'k'` (was `'w'`). Rg is also black but dashed and thinner.

---

## 20. uSAMY-pp: shared SAM windows (opt-in)

uSAMY-pp runs microSAM's image encoder once per particle, on a 128 px window around it.
The encoder upscales each window to 1024 px, so it accounts for nearly all of the time,
about 0.9 s per particle on a GTX 1650 Ti.

- **New option `shared_windows`** (`opts={'shared_windows': True}` for `pp.usamy` /
  `pp.seg_usamy`, or `usamy_pp.opts.shared_windows` in `usamy.yaml`). Default `False`;
  results without it are unchanged.
  - Nearby particles share one 128 px window, so the encoder runs once per window instead of
    once per particle.
  - From each ungrouped particle, its nearest neighbours join while all their padded boxes
    still fit in the window; the window is centred on the group.
  - Each particle keeps at least its usual padding as context, at the trained scale. A
    particle without such neighbours gets its usual window.
- **Measured** on the 73 eclif3 images (1038 particles), against the default:

  | | Result |
  |---|---|
  | Encoder calls | 172 instead of ~1005 |
  | Time | 168 s instead of ~15 min (about 5×) |
  | Accept/reject changes | none |
  | Mask IoU per particle | mean 0.89; 5th percentile 0.76 |
  | Particle `dp` | +1.25 % on average; median ±2.4 % |
  | Aggregate `dp_usamy` | +1.0 % on average; median ±1.4 %; largest 9 % |

  Particles come out about 1 % larger, likely because off-centre particles have less
  context on one side. Use the option for exploratory runs, and don't mix results with and
  without it in one comparison. Whether shared or own windows are closer to the truth was
  not tested.
- Batching the encoder (several windows per GPU call, masks unchanged) was also tried and
  dropped. On a 4 GB GPU a batch of 2 already overflows into shared memory: 2.6× slower.
  Batches of 4 or more run out of memory.
- `working/compare_shared_windows.py` (gitignored) repeats the comparison for a workspace
  that has `aggs` and `seg_pp`.

---

## 21. Masks and images matched by file name

Previously, `agg.Aggs(seg, pixsizes, imgs, fnames)` paired the masks, images, file names and
pixel sizes by list position. If `seg` came from a different or reordered image list, masks
were silently attached to the wrong images. The same held for the per-image results
passed to `pp.usamy(particles=, detections=)`, `aggs.view(primaries=)`,
`match_detects_to_aggs` and `atems.view(imgs, seg)`. Inside an `Aggs`, the tables were
already linked by `image_id` (section 16.3).

- **Images carry their file names.** `tools.load_imgs`, `load_dm` and
  `load_microscopy_images` return `imgs` as an `ImageList` (a `list` with `.fnames`), or a
  `LazyList` with `.fnames`. `ImageSet` still unpacks as `imgs, pixsizes, fnames`.
- **Every `seg_*` records them** in the new `SegResult.fnames` (taken from the images, or
  from an explicit `fnames=` keyword). `seg.image_ids` gives the matching `Aggs` keys.
  This covers `agg.seg_kmeans`, `seg_otsu`, `seg_sam2`, `seg_microsam`, `seg_usamy`,
  `seg_carboseg`, `seg_circles` and `pp.seg_usamy`.
- **`agg.Aggs(...)` matches by name** when the masks or `imgs` carry names. A name matches
  by full path, else by file stem (no folder or extension; case-insensitive on Windows).
  - The masks (with their `info` columns and YOLO detections) and the images are put in
    the order of `fnames`. They may also cover more images than `fnames`, so
    `agg.Aggs(seg, ps, imgs, fnames=fns[:3])` takes the first three images.
  - If the names cannot be matched (a name with no entry, or stems that repeat across
    folders when the full paths differ), an `atems.utils.NameMismatchWarning` lists the
    unmatched names and the entries with other names, and they are paired by position, as
    without names. If the counts also differ, the length check below then fails. Silence
    or escalate it with the `warnings` module, e.g.
    `warnings.simplefilter('error', NameMismatchWarning)`.
  - Without `fnames`, the names the images (or else the masks) carry are used, so
    `image_ids` are file stems instead of `img_0000`, ...
  - `pixsizes` are taken to be in the order of `fnames`, as the loaders return them.
  - New check: `fnames` and `imgs` must have one entry per mask (previously a mismatch
    failed later or went unnoticed).
- **Per-image inputs** (`utils.by_img_id`): a `SegResult` with names is matched to the
  `Aggs` images by name and may cover only some of them. Dicts may be keyed by `image_id`
  or file stem (strings) as well as by `img_id` (ints); unknown string keys are skipped
  with a `NameMismatchWarning`. This applies to `pp.usamy`
  (`particles=`, `detections=`), `aggs.view(primaries=)` and `match_detects_to_aggs`.
  `atems.view(imgs, seg, primaries=)` matches the same way when the images have names
  (or are file paths). There, names now default to the images' file stems.
- **Unchanged:** without names (plain lists, arrays, slices such as `imgs[:5]`, or a
  `SegResult` pickled before this change) everything is still matched by position. The
  computed values are identical, as the regression tests check. Saved `Aggs` pickles and
  `save_dir` folders load as before; `SegResult` and `LazyList` pickles without `fnames`
  get `fnames = None`. Lazy image lists stay lazy when reordered.
- Behaviour change: a string key such as `'3'` in a per-image dict used to be read as
  position 3. It is now looked up as an `image_id`.

## 22. Uniform console output

Every method now prints the same kind of block: a coloured header with its settings, then
a progress bar that ends in `DONE` (previously a separate `DONE!` line).

```
■ k-means  │  Aggregate segmentation
  Config    km.v6.1
  Device    CPU, 4 threads
  Input     2 images, 0.536–0.669 nm/px
  ━━━━━━━━━━━━━━━━━━━━━━━━━  100%  2/2  00:10  DONE
```

- The subtitle is the same within a family: `Aggregate segmentation` (`seg_*`),
  `Primary particle sizing` (`pp.*`) and `Bounding box detection` (YOLO). Loading and
  writing steps have none. Rows (`Target`, `Model`, `Config`, `Device`, `Options`,
  `Input`) appear only where they apply.
- `tools.header(name, rows, kind=)` prints the header and `tools.tqdm2` the bar, also for
  your own scripts. `tools.textdone()` ends a step that has no bar.
- Standalone MicroSAM and `load_data`/`save_data` use the same style; standalone MicroSAM
  now has a progress bar.
- Where the output cannot show the symbols (cp1252 pipes on Windows), plain characters
  are used instead.
- Only the printed text changed, not the computed values.
