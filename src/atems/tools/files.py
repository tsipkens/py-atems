"""Loading and saving images, pixel sizes, configuration and results."""

import json
import os
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import cv2
import pandas as pd
from PIL import Image

from ..utils import lazy_map, with_names
from .progress import tqdm2, header, textdone, textwarn, describe_input
from .image import overlay_scale, draw_yolo_detections

RASTER_EXT = ('.tif', '.tiff', '.jpg', '.jpeg', '.png')
DM_EXT = ('.dm3', '.dm4')


class ImageSet(NamedTuple):
    """
    Return type of the image loaders; unpacks as imgs, pixsizes, fnames = ...
    imgs also holds the file names (imgs.fnames: an ImageList or LazyList), so
    segmentation results can be matched to the images by name.
    """
    imgs: list          # 2D uint8 images
    pixsizes: np.ndarray  # nm/pixel (NaN if unknown)
    fnames: list        # file paths


def load_config(fn):
    """Load a JSON or YAML configuration file."""
    with open(fn) as f:
        if str(fn).lower().endswith('json'):
            return json.load(f)
        import yaml
        return yaml.safe_load(f)


#== IMAGES ================================================================#
def _read_gray(fn):
    return cv2.imread(fn, cv2.IMREAD_GRAYSCALE)


def _read_dm(path, to_scale=True):
    """DM3/DM4 file -> (uint8 image, scaled to 0..255 if to_scale; pixel size nm/px)."""
    from .. import dm_lib as dm
    with dm.open_dm(path) as f:  # closes the file
        pixsize = _dm_pixsize(f, os.path.basename(path))
        img = np.asarray(f.Image, dtype=np.float32)
    if img.ndim != 2 or not np.isfinite(img).all():
        raise ValueError('expected a finite 2D image')
    img = img - img.min()  # not in place: dm_lib may return a read-only buffer
    if to_scale and img.max() > 0:
        img = 255 * img / img.max()
    return img.astype(np.uint8), pixsize


def read_image(path, shape=None):
    """
    One grayscale image as the loaders give it (DM files scaled to uint8 as in
    load_dm), cropped to shape (height, width) if given (e.g. without the footer).
    """
    img = _read_dm(path)[0] if str(path).lower().endswith(DM_EXT) else _read_gray(str(path))
    if img is None:
        raise FileNotFoundError(f'Could not read image {path}')
    return img if shape is None else img[:shape[0], :shape[1]]


def load_imgs(fd=None, n=None, detect=False, lazy=False):
    """
    Load grayscale images.

    load_imgs()            file dialog to pick images.
    load_imgs('images')    every .tif/.jpg/.png in the folder.
    load_imgs(fd, n)       only images with indices n.
    detect=True            also crop the footer and find the pixel size
                           (pixsizes.csv in the folder if present, else OCR).
    lazy=True              read each image only when it is used (a LazyList that
                           keeps the last few); no footer cropping, so with
                           detect=True the pixel sizes must come from pixsizes.csv.

    Returns an ImageSet (imgs, pixsizes, fnames); with detect=False the
    images are uncropped and pixsizes are NaN.

    CHANGED: files are read in parallel threads and sorted by name, so the
    order no longer depends on the OS directory listing. If pixsizes.csv has
    a 'filenames' column, pixel sizes are matched by file name. Always
    returns an ImageSet (previously a bare list when detect=False).
    """
    if fd is None:
        from tkinter.filedialog import askopenfilenames
        fns = list(askopenfilenames(filetypes=[('Image files', '*.tif *.jpg *.png')]))
        if not fns:
            raise ValueError('No image selected.')
    elif isinstance(fd, str) and os.path.isdir(fd):
        fns = sorted(os.path.join(fd, f) for f in os.listdir(fd)
                     if f.lower().endswith(RASTER_EXT))
    elif isinstance(fd, str) and fd.lower().startswith('http'):
        fns = [fd]
    else:
        raise FileNotFoundError(f'Not a folder: {fd}')

    if n is not None:
        fns = [fns[i] for i in np.atleast_1d(n)]

    header('Loading images ...',
           {'Input': describe_input(len(fns)) + (', read on access' if lazy else '')})
    if lazy:
        csv = fd is not None and os.path.exists(os.path.join(fd, 'pixsizes.csv'))
        if detect and not csv:
            raise ValueError('lazy=True with detect=True needs pixsizes.csv in the folder '
                             '(footer OCR reads every image).')
        pixsizes = load_pixsizes(fd, filenames=fns) if detect else np.full(len(fns), np.nan)
        textdone()
        return ImageSet(lazy_map(read_image, fns, fnames=fns), np.asarray(pixsizes, float), fns)

    with ThreadPoolExecutor() as ex:
        raw = list(tqdm2(ex.map(_read_gray, fns), total=len(fns)))

    if not detect:
        return ImageSet(with_names(raw, fns), np.full(len(raw), np.nan), fns)

    Imgs = [{'fname': f, 'raw': r} for f, r in zip(fns, raw)]
    if fd is not None and os.path.exists(os.path.join(fd, 'pixsizes.csv')):
        pixsizes = load_pixsizes(fd, filenames=fns)
        for img, p in zip(Imgs, pixsizes):
            img['cropped'], img['pixsize'] = img['raw'], p
    else:
        try:
            Imgs = detect_footer_scale(Imgs)
        except Exception as e:
            textwarn(f'Could not get pixel size ({e}).')
            for img in Imgs:
                img['cropped'], img['pixsize'] = img['raw'], np.nan

    return ImageSet(with_names([i['cropped'] for i in Imgs], fns),
                    np.array([i.get('pixsize', np.nan) for i in Imgs], dtype=float), fns)


def detect_footer_scale(Imgs):
    """
    Crop footers and read the pixel size with OCR (pytesseract).

    CHANGED: images without a white footer now fall back to looking for a
    black footer (previously an IndexError skipped that fallback).
    """
    import pytesseract
    from pytesseract import Output
    # CHANGED: the executable comes from TESSERACT_CMD, else the usual Windows
    # install path if it exists, else whatever 'tesseract' is on the PATH.
    win_default = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    cmd = os.getenv('TESSERACT_CMD') or (win_default if os.path.isfile(win_default) else None)
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    keywords = ['nm/pix', 'nmlpix', 'nm/plx', 'nm/101x', 'um/pix', 'umlpix', 'um/plx',
                'um/101x', 'pm/pix', 'pmlpix', 'pm/plx', 'pm/101x', 'nm', 'um', 'pm']

    header('Read footers and scale', {'Input': describe_input(len(Imgs))})
    for img in tqdm2(Imgs):
        raw = img['raw']
        rows = np.flatnonzero(np.sum(raw, axis=1) > 0.9 * raw.shape[1] * 255)  # white
        if rows.size == 0:
            rows = np.flatnonzero(np.sum(raw, axis=1) == 0)  # black (e.g., NRC)
        img['cropped'], img['pixsize'] = raw, np.nan
        if rows.size == 0:
            continue

        img['cropped'] = raw[:rows[0], :]
        footer = raw[rows[0]:, :]
        ocr = pytesseract.image_to_data(footer, output_type=Output.DICT)
        text = ' '.join(t for t in ocr['text'] if t.strip())

        end = next((text.find(k) for k in keywords if k in text), None)
        if end is not None:
            start = text.rfind(' ', 0, end - 1) + 1
            try:
                pixsize = float(text[start:end].strip())
                img['pixsize'] = pixsize * 1e3 if 'um' in text else pixsize
            except ValueError:
                pass

    if any(np.isnan([i['pixsize'] for i in Imgs])):
        textwarn('Warning: One or more footers or scales not found. The cropped image '
                 'is the raw image. Assign pixel size manually if needed.')
    return Imgs


def extract_scale_bar(image_path):
    """Length (px) of the widest bright bar-like object, assumed to be a scale bar."""
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h > best_area and h > 0 and w / h > 2:
            best, best_area = w, w * h
    print(f'Scale bar extracted. Length: {best}' if best else 'No scale bar detected.')
    return best


def load_dm(fd, n=None, to_scale=True, lazy=False):
    """
    Load DM3/DM4 images; returns an ImageSet (imgs, pixsizes [nm/px],
    fnames). Note: fnames are file names relative to fd (load_imgs gives paths).

    Files that cannot be read (corrupt tags, no usable calibration, not a
    finite 2D image) are skipped with a warning naming the file, so fnames
    lists only the files that were loaded.

    lazy=True reads only the calibration now and each image when it is used
    (a LazyList); a file whose pixels are unreadable then fails on access.
    """
    from .. import dm_lib as dm
    selected = _dm_files(fd, n)
    header('Load DM3/DM4', {
        'Input': describe_input(len(selected)) + (', pixels read on access' if lazy else '')})
    pixsizes, imgs, loaded, skipped = [], [], [], []
    for filename in tqdm2(selected):
        path = os.path.join(fd, filename)
        try:
            if lazy:
                with dm.open_dm(path) as f:
                    pixsize = _dm_pixsize(f, filename)
            else:
                img, pixsize = _read_dm(path, to_scale)
                imgs.append(img)
        except Exception as exc:  # one bad file should not stop the folder
            skipped.append((filename, exc))
            continue
        pixsizes.append(pixsize)
        loaded.append(filename)
    _warn_skipped(skipped)  # after the bar, so it is not split
    if lazy:
        paths = [os.path.join(fd, f) for f in loaded]
        imgs = lazy_map(partial(_dm_image, to_scale=to_scale), paths)
    return ImageSet(with_names(imgs, loaded), np.asarray(pixsizes, dtype=float), loaded)


def _dm_image(path, to_scale=True):
    return _read_dm(path, to_scale)[0]


def _warn_skipped(skipped):
    """One warning per DM file that could not be read."""
    for filename, exc in skipped:
        warnings.warn(f'Skipped {filename}: could not be read ({exc}). '
                      'The file may be corrupt; try a fresh copy.', stacklevel=3)


_LENGTH_NM = {'m': 1e9, 'mm': 1e6, 'um': 1e3, 'micron': 1e3, 'nm': 1.0, 'pm': 0.001,
              'a': 0.1, 'å': 0.1, 'angstrom': 0.1}


def _dm_files(fd, n=None):
    """Sorted DM3/DM4 file names in folder fd, optionally only indices n (as load_dm)."""
    fns = sorted(fn for fn in os.listdir(fd) if os.path.splitext(fn)[1].lower() in DM_EXT)
    return fns if n is None else [fns[i] for i in np.atleast_1d(n)]


def _dm_pixsize(f, filename):
    """nm/pixel from an open DM file (dm_lib.open_dm)."""
    size, unit = f.pxsize
    if isinstance(unit, bytes):
        unit = unit.decode('utf-8')
    unit = str(unit).strip().lower().replace('µ', 'u').replace('μ', 'u')
    if unit not in _LENGTH_NM:
        raise ValueError(f'{filename}: unsupported spatial unit {unit!r}.')
    return float(size) * _LENGTH_NM[unit]


# Imaging settings read by load_dm_meta: column -> (tag path endings to try, type).
# Paths are matched on their end, so DM3 ('root.ImageList.1.ImageTags...') and
# DM4/ncempy key prefixes both work.
DM_META_TAGS = {
    'voltage_kV':   (['Microscope Info.Voltage'], 'kV'),
    'mag':          (['Microscope Info.Indicated Magnification'], float),
    'mag_actual':   (['Microscope Info.Actual Magnification'], float),
    'mode':         (['Microscope Info.Operation Mode', 'Microscope Info.Imaging Mode'], str),
    'illumination': (['Microscope Info.Illumination Mode'], str),
    'microscope':   (['Microscope Info.Name', 'Microscope Info.Microscope',
                      'Session Info.Microscope'], str),
    'camera':       (['DataBar.Device Name', 'Acquisition.Device.Name'], str),
    'exposure_s':   (['DataBar.Exposure Time (s)',
                      'Acquisition.Parameters.High Level.Exposure (s)'], float),
    'binning':      (['DataBar.Binning'], int),
    'date':         (['DataBar.Acquisition Date'], str),
    'time':         (['DataBar.Acquisition Time'], str),
    'acquired_utc': (['Acquisition.Frame.Sequence.Acquisition Start Time (epoch)'], 'epoch_ms'),
    'operator':     (['Session Info.Operator', 'Microscope Info.Operator'], str),
    'specimen':     (['Session Info.Specimen', 'Microscope Info.Specimen'], str),
}


def _tag_value(tags, endings):
    """First non-empty tag whose key ends with one of `endings` (main image, not thumbnail)."""
    for end in endings:
        hits = [k for k in tags if str(k).endswith(end) and 'ImageTags' in str(k)]
        for k in sorted(hits, reverse=True):  # highest ImageList index = the image
            v = tags[k]
            if isinstance(v, bytes):
                v = v.decode('latin-1')
            if v is not None and str(v).strip() != '':
                return v
    return None


def _convert(v, kind):
    if v is None:
        return None
    try:
        if kind == 'kV':
            return float(v) / 1000.0
        if kind == 'epoch_ms':
            return pd.Timestamp(float(v), unit='ms', tz='UTC')
        if kind is str:
            return str(v).strip()
        return kind(float(v))
    except (TypeError, ValueError):
        return None


def load_dm_meta(fd, n=None, extra=None, tags=False):
    """
    Imaging settings from DM3/DM4 tags, one row per file (pandas DataFrame).

    fd    : folder (files sorted and selected with n exactly as load_dm, so
            row i belongs to image i), a single file, or a list of file paths.
            Unreadable files are skipped with a warning, as in load_dm. (A
            file load_dm skips only for its calibration or pixels still has a
            row here; match on fname if that matters.)
    extra : {column: tag path ending} for more tags, e.g.
            {'cs_mm': 'Microscope Info.Cs(mm)'} (raw values).
    tags  : also return the full tag dict per file: (df, [dict, ...]).

    Columns: fname, pixsize (nm/px), width, height, voltage_kV, mag (indicated),
    mag_actual, mode, illumination, microscope, camera, exposure_s, binning,
    date, time (as written by DigitalMicrograph), acquired_utc (from the epoch
    tag, if present), operator, specimen. Missing tags are None/NaN.

        imgs, pixsizes, fns = tools.load_dm(fd)
        info = tools.load_dm_meta(fd)
        aggs = aggs.add_image_columns(info)              # matched on file name
        aggs.df.join(aggs.images[['voltage_kV', 'mag']], on='img_id')   # per-aggregate
    """
    from .. import dm_lib as dm
    if isinstance(fd, (str, os.PathLike)) and os.path.isdir(fd):
        names = _dm_files(fd, n)
        paths = [os.path.join(fd, x) for x in names]
    else:
        paths = [os.fspath(fd)] if isinstance(fd, (str, os.PathLike)) else [os.fspath(p) for p in fd]
        if n is not None:
            paths = [paths[i] for i in np.atleast_1d(n)]
        names = paths
    spec = dict(DM_META_TAGS)
    spec.update({k: ([v], None) for k, v in (extra or {}).items()})

    rows, all_tags, skipped = [], [], []
    for name, path in zip(names, paths):
        try:
            f = dm.open_dm(path)
            f.close()  # tags, size and calibration are already in memory
            t = dict(f.tags)
        except Exception as exc:  # skipped as in load_dm, so rows stay aligned
            skipped.append((name, exc))
            continue
        row = {'fname': name}
        try:
            row['pixsize'] = _dm_pixsize(f, name)
        except (ValueError, KeyError, TypeError):
            row['pixsize'] = np.nan
        row['width'], row['height'] = f.width, f.height
        for col, (endings, kind) in spec.items():
            v = _tag_value(t, endings)
            row[col] = v if kind is None else _convert(v, kind)
        rows.append(row)
        all_tags.append(t)
    _warn_skipped(skipped)
    df = pd.DataFrame(rows)
    return (df, all_tags) if tags else df


def load_microscopy_images(fd):
    """Load raster and DM images in a folder with their nm/pixel calibration."""
    folder = Path(fd)
    if not folder.is_dir():
        raise FileNotFoundError(f'Image folder not found: {folder}')
    suffixes = {p.suffix.lower() for p in folder.iterdir() if p.is_file()}
    imgs, pixsizes, filenames = [], [], []
    if suffixes & set(RASTER_EXT):
        i, p, f = load_imgs(str(folder), detect=True)
        imgs += i; pixsizes += list(p); filenames += f
    if suffixes & set(DM_EXT):
        i, p, f = load_dm(str(folder))
        imgs += i; pixsizes += list(p); filenames += [str(folder / name) for name in f]
    if not imgs:
        raise ValueError(f'No supported images found in {folder}')
    return ImageSet(with_names(imgs, filenames), np.asarray(pixsizes, dtype=float), filenames)


def read_images(fd):
    """Read all images in a folder (sorted by name) into an (N, H, W) uint8 array."""
    paths = sorted(p for p in Path(fd).iterdir() if p.suffix.lower() in RASTER_EXT)
    return np.stack([np.asarray(Image.open(p).convert('L')) for p in paths])


#== PIXEL SIZES ===========================================================#
def load_pixsizes(fd, file='pixsizes.csv', filenames=None):
    """
    Read pixel sizes from a CSV ('pixsizes' column, optional 'filenames').
    If both the CSV and `filenames` give names, sizes are returned in the
    order of `filenames` (NaN where missing).
    """
    df = pd.read_csv(os.path.join(fd, file), header=0)
    if filenames is not None and 'filenames' in df.columns:
        lookup = dict(zip(df['filenames'], df['pixsizes']))
        return np.array([lookup.get(os.path.basename(f), np.nan) for f in filenames])
    return df['pixsizes'].values.flatten()


def write_pixsizes(fd, pixsizes, file='pixsizes.csv', filenames=None):
    data = {'pixsizes': pixsizes}
    if filenames is not None:
        data['filenames'] = [os.path.basename(p) for p in filenames]
    pd.DataFrame(data).to_csv(os.path.join(fd, file), index=False)


#== DATA ==================================================================#
def _ensure_folder(fname):
    fd = os.path.dirname(fname)
    if fd:
        os.makedirs(fd, exist_ok=True)


def save_data(fname, data):
    """Pickle data (e.g., a dict of variables)."""
    _ensure_folder(fname)
    header('Save data')
    with open(fname, 'wb') as file:
        pickle.dump(data, file)
    textdone()


def load_data(fname):
    """Load a pickled dict and return its values as a tuple."""
    header('Load data')
    with open(fname, 'rb') as file:
        data = pickle.load(file)
    print(f'  Loaded {_n_vars(data)} ({", ".join(data.keys())})')
    textdone()
    return tuple(data.values())


_WORKSPACE_TAG = 'atems_workspace'


def _n_vars(d):
    return f'{len(d)} variable{"" if len(d) == 1 else "s"}'


def _without_images(x):
    """Copy of an Aggs / ImageSet without its images (other objects unchanged)."""
    if hasattr(x, 'labels') and hasattr(x, 'df') and hasattr(x, '_subset'):  # Aggs
        y = x._subset(x.df)
        y.imgs = None
        return y
    if isinstance(x, ImageSet):
        return x._replace(imgs=None)
    return x


def save_workspace(fname, images=True, **variables):
    """
    Save named results to one compressed file (gzip pickle) to load later.

        tools.save_workspace('out/run1.pkl.gz', aggs=aggs, seg=seg, seg_pp=seg_pp,
                             pixsizes=pixsizes, fns=fns)
        ws = tools.load_workspace('out/run1.pkl.gz')      # dict: ws['aggs'], ...
        globals().update(ws)                               # or restore the names

    Anything picklable can be saved: Aggs (with meta), SegResult (with particle
    records), ImageSet, arrays, DataFrames, dicts, lists.

    images=False drops the images held by Aggs and ImageSet objects (labels,
    tables and meta are kept), which makes the file much smaller; reload the
    images from their files if needed. Other variables are saved as passed, so
    leave out a separate `imgs` list as well.

    Only load workspaces from a trusted source (unpickling can run code).
    The file records the atems version; loading with a very different version
    may fail if the classes have changed.
    """
    import gzip
    from datetime import datetime
    from .. import __version__
    if not variables:
        raise ValueError('Nothing to save: pass variables as keywords, e.g. aggs=aggs.')
    if not images:
        variables = {k: _without_images(v) for k, v in variables.items()}
    payload = {_WORKSPACE_TAG: 1, 'version': __version__,
               'saved': datetime.now().isoformat(timespec='seconds'),
               'variables': variables}
    _ensure_folder(fname)
    tmp = f'{fname}.tmp'
    with gzip.open(tmp, 'wb', compresslevel=3) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, fname)  # no half-written file if interrupted
    mb = os.path.getsize(fname) / 1e6
    print(f'Saved {_n_vars(variables)} ({", ".join(variables)}) to {fname} '
          f'({mb:.1f} MB{"" if images else ", without images"}).')


def load_workspace(fname):
    """
    Load a file written by save_workspace; returns a dict {name: value}.
    Use globals().update(tools.load_workspace(fname)) to restore the names.
    Only load files from a trusted source.
    """
    import gzip
    from .. import __version__
    with gzip.open(fname, 'rb') as f:
        payload = pickle.load(f)
    if not (isinstance(payload, dict) and payload.get(_WORKSPACE_TAG)):
        raise ValueError(f'{fname} is not an atems workspace (see tools.save_workspace).')
    variables = payload['variables']
    note = '' if payload.get('version') == __version__ else \
        f'; saved with atems {payload.get("version")}, running {__version__}'
    print(f'Loaded {_n_vars(variables)} ({", ".join(variables)}) '
          f'saved {payload.get("saved")}{note}.')
    return variables


def write_aggs(fname, Aggs):
    """Write an Aggs table (agg.Aggs or DataFrame) to Excel."""
    _ensure_folder(fname)
    header('Write aggregates')
    df = Aggs.df if hasattr(Aggs, 'df') else pd.DataFrame(Aggs)
    df.drop(columns=[c for c in ('image', 'binary') if c in df.columns]).to_excel(fname, index=False)
    textdone()


#== WRITING IMAGES ========================================================#
def write_images(fd, imgs, pixsizes=None, fnames=None, prefix=''):
    """
    Write images to PNG files (optionally with a burned-in scale bar).
    CHANGED: the input list is no longer modified when adding scale bars.
    """
    os.makedirs(fd, exist_ok=True)
    prefix = prefix + '_' if prefix else ''
    if fnames is None:
        fnames = [os.path.join(fd, f'{prefix}{ii:03d}.png') for ii in range(len(imgs))]
    header('Write images', {'Input': describe_input(len(imgs), pixsizes)})
    for ii in tqdm2(range(len(imgs))):
        img = imgs[ii] if pixsizes is None else overlay_scale(imgs[ii], pixsizes[ii])
        Image.fromarray(img).save(fnames[ii])


def write_binary(fd, imgs, imgs_binary, pixsizes=None, ext='svg', **kwargs):
    """
    Write each image with its mask overlay (raster image, vector outline).
    CHANGED: figures are now closed after saving and `pixsizes` works
    (previously raised a TypeError).
    """
    from .plot import show, save_fig
    import matplotlib.pyplot as plt
    os.makedirs(fd, exist_ok=True)
    pixsizes = kwargs.pop('pixsize', pixsizes)
    header('Write figures', {'Input': describe_input(len(imgs), pixsizes)})
    b = show(imgs, imgs_binary, pixsizes=pixsizes, idx=[0], **kwargs)  # renders any item
    for ii in tqdm2(range(len(imgs))):
        b.save(os.path.join(fd, f'{ii:03d}.{ext}'), items=[ii])
    plt.close(b.fig)


def write_yolo_detections(fd, imgs, detections, fnames=None):
    """Write YOLO detection overlays (PNG) to a folder."""
    out = Path(fd)
    out.mkdir(parents=True, exist_ok=True)
    if len(imgs) != len(detections):
        raise ValueError('imgs and detections must contain the same number of items.')
    if fnames is not None and len(fnames) != len(imgs):
        raise ValueError('fnames and imgs must contain the same number of items.')
    header('Write YOLO detections', {'Input': describe_input(len(imgs)), 'Output': out.resolve()})
    for ii in tqdm2(range(len(imgs))):
        name = f'{ii:03d}_yolo.png' if fnames is None else Path(fnames[ii]).stem + '_yolo.png'
        Image.fromarray(draw_yolo_detections(imgs[ii], detections[ii])).save(out / name)


def dm32img(fd, n=None, ext='png'):
    """Convert DM3/DM4 files in a folder to images (written next to them)."""
    imgs, _, fns = load_dm(fd, n)
    header('Write images', {'Input': describe_input(len(imgs))})
    for img, fn in zip(tqdm2(imgs), fns):
        cv2.imwrite(os.path.join(fd, f'{fn}.{ext}'), img)
