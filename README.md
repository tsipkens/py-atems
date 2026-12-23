<p align="left">
  <img src="docs/atems_logo.svg" alt= "# ATEMS" width="55%">
</p>

(***Py***thon ***A***nalysis tools for **_TEM_** images of ***S***oot)

---

A python codebase to analyze TEM images of soot, which includes new methods associated with this project and a compilation of other pre-existing methods into a single Python package. The original implementation was a port of previous MATLAB code (https://github.com/tsipkens/atems), which was described by [Sipkens et al. (2023)][joss24].

<p align="left">
  <img width="350" src="docs/header.png">
</p>

---

### Installation

```shell
conda env create -f environment.yml    # creates the 'atems' env and runs `pip install -e .`
# or, in an existing environment:
pip install -e .
```

Model files (ONNX/PyTorch) are not included. They are read from `models/` in this
folder, or from the folder given by the `ATEMS_MODEL_DIR` environment variable.

Run the tests with `pytest` (or `pytest -m "not slow"` for the quick subset).

### Quick start

```python
import matplotlib.pyplot as plt
from atems import tools, agg, pp

imgs, pixsizes, fns = tools.load_imgs('images', detect=True)
seg = agg.seg_kmeans(imgs, pixsizes, v='v6.1')   # SegResult: seg.binary = masks

aggs = agg.Aggs(seg, pixsizes, imgs, fns)  # table of aggregates + masks
aggs = pp.pcm(aggs)                         # new Aggs with primary particle size (dp_pcm)

aggs.view()                    # scroll through all images + masks in a browser viewer
aggs.show(img_ids=[0, 1, 2])   # static figure (<= 20 images) with masks and annotations
aggs.gallery(sort_by='da')     # static figure of cropped aggregates
aggs.show_agg(0).save('agg0.pdf')  # raster image + editable vector annotations
plt.show()
```

**Two ways to look at images.**

- **Browsing:** `atems.view(imgs, seg, pixsizes=pixsizes, names=fns)` or `aggs.view()` opens a
  local web viewer. Call `viewer.show()` to embed it in a notebook, or open `viewer.url`.
  It is keyboard driven (`←/→`, `f` flag, `m` mask, `o` outline, `s` scale bar, `?` help), with zoom and pan.
  It handles hundreds of large images, and flags are saved to `flags.json`.
  `aggs.view(primaries='kook')` (after `pp.hough_kook2`; also `'hough_simple'`, `'usamy'`) adds a
  toggle (`p`) to shade the primary particles instead of the aggregates. `aggs.view()` also
  draws the da and dp circles on each aggregate, as `aggs.show()` does (`c` toggles them;
  `circles=('da', 'dp', 'Rg')`, `dp_type='pcm'`).
- **Figures:** `tools.show` / `aggs.show` / `aggs.gallery` draw one static matplotlib
  figure of up to 20 panels, with vector annotations, for detailed and saved plots.

**Saving results.** Save named results to one compressed file and load them later by name:

```python
tools.save_workspace('out/run1.pkl.gz', aggs=aggs, seg=seg, pixsizes=pixsizes, fns=fns)

ws = tools.load_workspace('out/run1.pkl.gz')   # dict: ws['aggs'], ws['seg'], ...
globals().update(ws)                            # or restore the variable names
```

- Anything picklable can be saved: `Aggs` (with `meta`), `SegResult` (with uSAMY particle
  records), `ImageSet`, arrays, DataFrames and dicts.
- `images=False` leaves out the images inside `Aggs` and `ImageSet` objects (masks, tables and
  `meta` are kept), which makes the file much smaller. Plots then draw the masks without the
  TEM image.
- Workspaces are pickles: load them only from a trusted source, and with a similar atems
  version. For results to keep long term or share, also export the table with
  `aggs.df.to_csv('out/aggs.csv')` (or `aggs.to_excel(...)`).
- `aggs.save('out/aggs.pkl.gz')` / `agg.Aggs.load(...)` save and load a single `Aggs`.
- `aggs.save_dir('out/run1')` / `agg.Aggs.load_dir('out/run1')` save an `Aggs` as a folder
  of portable files (CSV tables, PNG labels; no pickle). Loading is lazy: images are read
  when used. See *Data structures* below, including how moved source images are found.

### Data structures

<p align="left">
  <img src="docs/pipeline.svg"
       alt="images → agg.seg_* → SegResult → agg.Aggs(seg, pixsizes, imgs, fnames) → Aggs → pp.* → Aggs">
</p>

**Source images** are referenced, not copied (unless `save_dir(..., images=True)`).
`save_dir` stores each image's path relative to the images' common folder (the *image
root*), and records that root both as an absolute path and relative to the saved project
folder. So a project still finds its images after the project and data move together, or
when another user opens it from the same layout (e.g. a shared Dropbox). If the images are
elsewhere, point to them with `agg.Aggs.load_dir('out/run1', image_dir='path/to/images')`.
Images can be in their original subfolders or all in one folder.

**`SegResult`** is returned by every `agg.seg_*`. It holds per-image instance label images
(`.labeled`) and masks (`.binary`; either one is derived from the other when used),
`.instances` (one row per instance: `img_id`, `label`, box, area, plus the method's
`.info` columns such as the YOLO class), `.detections` (YOLO boxes) and `.fnames`.

**Matching by file name.** The images from `tools.load_imgs` / `load_dm` carry their file
names (`imgs.fnames`), and each `seg_*` copies them to `seg.fnames`. `agg.Aggs(seg,
pixsizes, imgs, fnames)` then matches masks and images to `fnames` by name (full path,
else file stem), so a different order or a superset still pairs correctly. Names that
cannot be matched give a `NameMismatchWarning` naming them, and are paired by position. `pp.usamy(particles=seg)` and `aggs.view(primaries=seg)` match the
same way. Results without names (plain lists, slices like `imgs[:5]`) are matched by
position.

**`Aggs`** is a set of tables linked by stable keys, plus one label image per image:

| Table | One row per | Key | Links |
|---|---|---|---|
| `aggs.images` | image | `image_id` (file stem) | index `img_id` = position in `aggs.labels` / `aggs.imgs` |
| `aggs.df` | aggregate | (`image_id`, `label`) | mask = `aggs.labels[img_id] == label` |
| `aggs.primaries` | primary particle (all methods) | (`image_id`, `pp_id`) | `label` = aggregate under its centre (0 = none); `det_id` = its YOLO box |
| `aggs.detections` | YOLO box | (`image_id`, `det_id`) | `kind`: `'aggregate'` or `'primary'` |

Mapping between them:

- `aggs.img_id_of(image_id)` gives the position of an image. `aggs.mask(i)` and
  `aggs.crop(i)` give the mask and image crop of aggregate `i` (index of `aggs.df`).
- `aggs.particles('usamy', cols=['da'])` joins the particles to their aggregates (adds the
  aggregate `id` and chosen columns). `pp.summarize_primaries` turns that join into
  per-aggregate columns (`dp_<method>`, `dp_std_<method>`, `n_pp_<method>`).
- `aggs.primary_shapes('kook')` gives the particles per image as circles or masks, for
  `aggs.view(primaries=...)` and `tools.show(..., instances=...)`.
- `aggs.add_image_columns(tools.load_dm_meta(fd))` adds imaging settings to
  `aggs.images`; `aggs.df.join(aggs.images[['voltage_kV']], on='img_id')` brings them to
  the aggregates.
- Filtering (`aggs[aggs.da > 50]`, `.query`, `.sort`) returns a new `Aggs` with a smaller
  `df`. It shares the images, labels and other tables; joins and views use only the kept
  aggregates. `agg.Aggs.concat([a, b], keys=['run1', 'run2'])` combines runs.
- `pp.*` methods return a new `Aggs` and never change their input.

Images can be plain lists or a `LazyList` (read on access: `load_imgs(..., lazy=True)`,
`load_dm(..., lazy=True)`, `Aggs.load_dir`). `aggs.meta` holds results that are not tables
(e.g. the `pp.edm_sbs` curve).

See [docs/CHANGES.md](docs/CHANGES.md) for the plotting and `Aggs` overhaul, speed-ups and
changes in computed values relative to earlier versions. Older scripts written for
`import tools, agg, pp` work with `from atems.legacy import tools, agg, pp` (section 9 of that file).

---

### License

This software is released under a GNU GENERAL PUBLIC LICENSE license (see the corresponding license file for details).

### Contributors and acknowledgements

Direct contributors include [Timothy Sipkens](https://github.com/Hamed-NKR), [Hamed Nikookar](https://github.com/Hamed-NKR), [Max Frei](https://github.com/maxfrei750), and [Ethan Xiong](https://github.com/etxthelegend). Pieces of this code were adapted from various sources and features snippets written by several individuals, including [Darwin Zhu](https://github.com/darwinz7), [Ramin Dastanpour](https://github.com/rdastanpour), [Una Trivanovic](https://github.com/unatriva), Alberto Baldelli, Yiling Kang, Yeshun (Samuel) Ma, and Steven Rogak.

This program contains very significantly modified versions of the code distributed with [Dastanpour et al. (2016)][dastanpour2016]. The most recent version of the Dastanpour et al. code prior to this overhaul is available at https://github.com/unatriva/UBC-PCM (which itself presents a minor update from the original). That code forms the basis for some of the methods underlying the manual processing and the PCM method used in this code, as noted in the README above. However, significant optimizations have improved code legibility, performance, and maintainability (e.g., the code no longer uses global variables).

A snapshot of the dm3_lib (https://github.com/nanobore/dm3) for reading in DM3 files is included in this program, and represents a Python adaptation of an original ImageJ plugin by Greg Jefferis.

The following analysis methods were adapted for inclusion here or have accompanying repositories elsewhere:

**hough_kook\***. Corresponds to a Pythong translation of the MATLAB code of [Kook et al. (2015)][kook]. Code was also modified to accommodate the expected inputs and outputs common to the other functions.

**edm_sbs**. This code also contain an adaptation of the EDM-SBS method of [Bescond et al. (2014)][bescond]. We thank the authors, in particular Jérôme Yon, for their help in understanding their original [Scilab code and ImageJ plugin](https://www.coria.fr/en/edm-sbs-automated-analysis-of-tem-images/). Modifications to allow the method to work directly on binary images (rather than a custom output from ImageJ) and to integrate the method into the MATLAB environment may present some minor compatibility issues, but allows use of the aggregate segmentation methods given in the **agg** package.

**carboseg**. This method is a CNN-based segmentation method associated with [Sipkens et al. (2021)][ptech.cnn]. The corresponding ONNX file is available **[here](https://github.com/maxfrei750/CarbonBlackSegmentation/releases/download/v1.0/FPN-resnet50-imagenet.onnx)**. The file is to be placed in the models folder. See the [CarbonBlackSegmentation](https://github.com/maxfrei750/CarbonBlackSegmentation) repository for information on training.

### How to cite

When using this code, please cite:

> [Sipkens et al., (2024). atems: Analysis tools for TEM images of carbonaceous particles. _Journal of Open Source Software_, **9**(99) 6416.][joss24]

Codes should also acknowledge the corresponding studies for the original methods listed under the acknowledgements above. When using the _k_-means segmentation procedure, please cite:

> [Sipkens, T. A., Rogak, S. N. (2021). Technical note: Using k-means to identify soot aggregates in transmission electron microscopy images. Journal of Aerosol Science, 105699.][jaskmeans]

### References

[Bescond, A., Yon, J., Ouf, F. X., Ferry, D., Delhaye, D., Gaffié, D., Coppalle, A. & Rozé, C. (2014). Automated determination of aggregate primary particle size distribution by TEM image analysis: application to soot. Aerosol Science and Technology, **48**(8) 831-841.][bescond]

[Dastanpour, R., Boone, J. M., & Rogak, S. N. (2016). Automated primary particle sizing of nanoparticle aggregates by TEM image analysis. Powder Technology, **295** 218-224.][dastanpour2016]

[Dastanpour, R., & Rogak, S. N. (2014). Observations of a correlation between primary particle and aggregate size for soot particles. Aerosol Science and Technology, **48**(10) 1043-1049.][dastanpour2014]

[Kheirkhah, P., Baldelli, A., Kirchen, P. & Rogak, S., (2020). Development and validation of a multi-angle light scattering method for fast engine soot mass and size measurements. Aerosol Science and Technology, **54**(9), 1083-1101.][kheirkhah20]

[Kook, S., Zhang, R., Chan, Q. N., Aizawa, T., Kondo, K., Pickett, L. M., Cenker, E., Bruneaux, G., Andersson, O., Pagels, J., & Nordin, E. Z. (2016). Automated detection of primary particles from transmission electron microscope (TEM) images of soot aggregates in diesel engine environments. _SAE International Journal of Engines_, **9**(1) 279-296.][kook]

[Sipkens, T. A., Zhou., L., Rogak, S. N. (2020). Aggregate-level segmentation of soot TEM images by unsupervised machine learning. _European Aerosol Conference_, Aachen, Germany.][eac20]

[Sipkens, T. A., Rogak, S. N. (2021). Technical note: Using k-means to identify soot aggregates in transmission electron microscopy images. _Journal of Aerosol Science_, 105699.][jaskmeans]

[Sipkens, T. A., Dastanpour, R., Trivanovic, U., Nikookar, H., Rogak, S. N. (2024). atems: Analysis tools for TEM images of carbonaceous particles. _Journal of Open Source Software_, **9**(99) 6416.][joss24]

[Sipkens, T.A., Frei, M., Baldelli, A., Kirchen, P., Kruis, F. E., & Rogak, S. N. (2021) Characterizing soot in TEM images using a convolutional neural network. Powder Technology.][ptech.cnn]

[Trivanovic, U., Sipkens, T. A., Kazemimanesh, M., Baldelli, A., Jefferson, A. M., Conrad, B. M., Johnson, M. R., Corbin, J. C., Olfert, J. S., & Rogak, S. N. (2020). Morphology and size of soot from gas flares as a function of fuel and water addition. _Fuel_, **279** 118478.][triv20]

[kook]: https://doi.org/10.4271/2015-01-1991
[dastanpour2016]: https://doi.org/10.1016/j.powtec.2016.03.027
[dastanpour2014]: https://doi.org/10.1080/02786826.2014.955565
[bescond]: https://doi.org/10.1080/02786826.2014.932896
[triv20]: https://doi.org/10.1016/j.fuel.2020.118478
[eac20]: https://doi.org/10.13140/RG.2.2.14433.12648
[jaskmeans]: https://doi.org/10.1016/j.jaerosci.2020.105699
[kheirkhah20]: https://doi.org/10.1080/02786826.2020.1758623
[ptech.cnn]: https://doi.org/10.1016/j.powtec.2021.04.026
[joss24]: https://doi.org/10.21105/joss.06416
