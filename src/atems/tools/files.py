"""Loading and saving images, pixel sizes, configuration and results."""

import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import cv2
import pandas as pd
from PIL import Image

from .progress import tqdm2, textdone
from .image import overlay_scale, draw_yolo_detections

RASTER_EXT = ('.tif', '.tiff', '.jpg', '.jpeg', '.png')
DM_EXT = ('.dm3', '.dm4')


class ImageSet(NamedTuple):
    """Return type of the image loaders; unpacks as imgs, pixsizes, fnames = ..."""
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


def load_imgs(fd=None, n=None, detect=False):
    """
    Load grayscale images.

    load_imgs()            file dialog to pick images.
    load_imgs('images')    every .tif/.jpg/.png in the folder.
    load_imgs(fd, n)       only images with indices n.
    detect=True            also crop the footer and find the pixel size
                           (pixsizes.csv in the folder if present, else OCR).

    Returns an ImageSet (imgs, pixsizes, fnames); with detect=False the
    images are uncropped and pixsizes are NaN.

    CHANGED: files are read in parallel threads and sorted by name, so the
    order no longer depends on the OS directory listing. If pixsizes.csv has
    a 'filenames' column, pixel sizes are matched by file name. Always
    returns an ImageSet (previously a bare list when detect=False).
    """
    print('Loading images:')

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

    with ThreadPoolExecutor() as ex:
        raw = list(tqdm2(ex.map(_read_gray, fns), total=len(fns)))
    print('Images loaded.\n')

    if not detect:
        return ImageSet(raw, np.full(len(raw), np.nan), fns)

    Imgs = [{'fname': f, 'raw': r} for f, r in zip(fns, raw)]
    if fd is not None and os.path.exists(os.path.join(fd, 'pixsizes.csv')):
        pixsizes = load_pixsizes(fd, filenames=fns)
        for img, p in zip(Imgs, pixsizes):
            img['cropped'], img['pixsize'] = img['raw'], p
    else:
        try:
            Imgs = detect_footer_scale(Imgs)
        except Exception as e:
            print(f'Could not get pixel size ({e}).')
            for img in Imgs:
                img['cropped'], img['pixsize'] = img['raw'], np.nan

    print('Image import complete.\n')
    return ImageSet([i['cropped'] for i in Imgs],
                    np.array([i.get('pixsize', np.nan) for i in Imgs], dtype=float), fns)


def detect_footer_scale(Imgs):
    """
    Crop footers and read the pixel size with OCR (pytesseract).

    CHANGED: images without a white footer now fall back to looking for a
    black footer (previously an IndexError skipped that fallback).
    """
    print('Looking for footers/scale:')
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
        print('\033[93mWarning: One or more footers or scales not found. The cropped image '
              'is the raw image. Assign pixel size manually if needed.\033[0m')
    else:
        print('Footer found for all images.\n')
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


def load_dm(fd, n=None, to_scale=True):
    """
    Load DM3/DM4 images; returns an ImageSet (imgs, pixsizes [nm/px],
    fnames). Note: fnames are file names relative to fd (load_imgs gives paths).
    """
    from .. import dm_lib as dm
    print('Loading DM3/DM4 files:')
    fns = sorted(fn for fn in os.listdir(fd) if os.path.splitext(fn)[1].lower() in DM_EXT)
    selected = fns if n is None else [fns[i] for i in np.atleast_1d(n)]
    factors = {'m': 1e9, 'mm': 1e6, 'um': 1e3, 'micron': 1e3, 'nm': 1.0, 'pm': 0.001,
               'a': 0.1, 'å': 0.1, 'angstrom': 0.1}
    pixsizes = np.zeros(len(selected))
    imgs = []
    for ii, filename in enumerate(tqdm2(selected)):
        f = dm.open_dm(os.path.join(fd, filename))
        size, unit = f.pxsize
        if isinstance(unit, bytes):
            unit = unit.decode('utf-8')
        unit = str(unit).strip().lower().replace('µ', 'u').replace('μ', 'u')
        if unit not in factors:
            raise ValueError(f'{filename}: unsupported spatial unit {unit!r}.')
        pixsizes[ii] = float(size) * factors[unit]

        img = np.asarray(f.Image, dtype=np.float32)
        if img.ndim != 2 or not np.isfinite(img).all():
            raise ValueError(f'{filename}: expected a finite 2D image.')
        img = img - img.min()  # not in place: dm_lib may return a read-only buffer
        if to_scale and img.max() > 0:
            img = 255 * img / img.max()
        imgs.append(img.astype(np.uint8))
    print('\n')
    return ImageSet(imgs, pixsizes, selected)


def load_dm3(fd, n=None, to_scale=True):
    """Legacy name for load_dm (DM3 and DM4)."""
    return load_dm(fd, n=n, to_scale=to_scale)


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
    return ImageSet(imgs, np.asarray(pixsizes, dtype=float), filenames)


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
    print('Saving data ...')
    with open(fname, 'wb') as file:
        pickle.dump(data, file)
    textdone()


def load_data(fname):
    """Load a pickled dict and return its values as a tuple."""
    print('Loading data...')
    with open(fname, 'rb') as file:
        data = pickle.load(file)
    print(f'Loaded {len(data)} variables: ({", ".join(data.keys())})')
    textdone()
    return tuple(data.values())


def write_aggs(fname, Aggs):
    """Write an Aggs table (agg.Aggs or DataFrame) to Excel."""
    _ensure_folder(fname)
    print('Writing Aggs ...')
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
    print('Writing images:')
    for ii in tqdm2(range(len(imgs))):
        img = imgs[ii] if pixsizes is None else overlay_scale(imgs[ii], pixsizes[ii])
        Image.fromarray(img).save(fnames[ii])
    print('\n')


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
    print('Writing figures (w/ binary mask):')
    b = show(imgs, imgs_binary, pixsizes=pixsizes, per_page=1, interactive=False, **kwargs)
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
    print('Writing YOLO detection images:')
    for ii in tqdm2(range(len(imgs))):
        name = f'{ii:03d}_yolo.png' if fnames is None else Path(fnames[ii]).stem + '_yolo.png'
        Image.fromarray(draw_yolo_detections(imgs[ii], detections[ii])).save(out / name)
    print(f'YOLO images saved to: {out.resolve()}\n')


def dm32img(fd, n=None, ext='png'):
    """Convert DM3/DM4 files in a folder to images (written next to them)."""
    imgs, _, fns = load_dm(fd, n)
    print('Writing images:')
    for img, fn in zip(tqdm2(imgs), fns):
        cv2.imwrite(os.path.join(fd, f'{fn}.{ext}'), img)
