"""
HTTP server (standard library only) and the notebook-facing launcher.

Endpoints
---------
    GET  /                 the single-page viewer (static/index.html)
    GET  /index            JSON list [{i, name, w, h, pixsize, has_mask, flag, v, mv}]
    GET  /img/{i}          ~1000 px wide JPEG; ?full=1 full resolution; ?thumb=1 160 px
    GET  /mask/{i}         palette PNG (index 0 transparent); ?full=1 full resolution
    GET  /outline/{i}      mask outlines, same colours; ?full=1 full resolution
    GET  /pp/{i}?m=name    primary particles of method `name` as JSON shapes
                           [{x, y, r} | {d}, a] in full-res pixels (see primaries.py)
    GET  /circ/{i}         per-aggregate circles [{x, y, da, dp, Rg}] (radii in full-res
                           pixels; keys optional), drawn like the static aggs.show()
    POST /flag           {"i": 3, "flag": true}  -> persisted to flags.json
    POST /hello, /ping, /bye   page open / alive / closed (body: page id); for Viewer.wait()
"""
import json
import os
import re
import socket
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import convert as cv
from . import primaries as ppx
from ..utils import names_of, match_names, take

STATIC = os.path.join(os.path.dirname(__file__), 'static')
DEFAULT_CACHE = os.path.join(tempfile.gettempdir(), 'atems_viewer_cache')
IMAGE_EXT = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')


# -- dataset -----------------------------------------------------------------
def _name_of(src, i):
    if isinstance(src, (str, os.PathLike)):
        return os.path.splitext(os.path.basename(os.fspath(src)))[0]
    return f'img_{i:04d}'


def _shape_of(src):
    """(height, width) without decoding the full file when possible."""
    if isinstance(src, (str, os.PathLike)):
        fn = os.fspath(src)
        if fn.lower().endswith('.npy'):
            s = np.load(fn, mmap_mode='r').shape
        else:
            try:
                import tifffile
                if not fn.lower().endswith(('.tif', '.tiff')):
                    raise ImportError
                with tifffile.TiffFile(fn) as t:
                    s = t.pages[0].shape
            except ImportError:
                from PIL import Image
                with Image.open(fn) as im:
                    return im.height, im.width
    else:
        s = np.shape(src)
    if len(s) == 3 and s[-1] not in (3, 4):
        s = s[1:]
    return int(s[0]), int(s[1])


CIRCLE_KEYS = ('da', 'dp', 'Rg')   # radii the page knows how to draw (see index.html)


def _normalize_circles(circles, n):
    """
    circles: None, or one entry per image: None or a list of records
    {x, y, da/dp/Rg: radius} in full-res pixels, with pixel centres at
    integer coordinates (as in aggs.df cx/cy). Returns JSON-ready lists with
    centres moved to +0.5 (SVG pixel centres) and non-finite radii dropped.
    """
    if circles is None:
        return [None] * n
    circles = list(circles)
    if len(circles) != n:
        raise ValueError(f'{n} images but {len(circles)} circle lists.')
    out = []
    for recs in circles:
        if recs is None:
            out.append(None)
            continue
        keep = []
        for r in recs:
            x, y = float(r['x']), float(r['y'])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            rec = {'x': round(x + 0.5, 2), 'y': round(y + 0.5, 2)}
            for k in CIRCLE_KEYS:
                v = r.get(k)
                if v is not None and np.isfinite(v) and v > 0:
                    rec[k] = round(float(v), 2)
            if len(rec) > 2:
                keep.append(rec)
        out.append(keep)
    return out


class Dataset:
    """Image/mask sources, cache keys and flags (thread-safe)."""

    def __init__(self, images, masks=None, names=None, pixsizes=None, ids=None,
                 flags_path='flags.json', cache_dir=None, preview_width=cv.PREVIEW_WIDTH,
                 workers=None, primaries=None, circles=None):
        images = list(images)
        n = len(images)
        if n == 0:
            raise ValueError('No images to view.')
        self.primaries = ppx.normalize(primaries, n)   # {name: per-image input}
        self.circles = _normalize_circles(circles, n)  # per image: list of records or None
        self._pp_cache = {}                             # (name, i, mask key) -> JSON bytes
        masks = [None] * n if masks is None else list(masks)
        if len(masks) != n:
            raise ValueError(f'{n} images but {len(masks)} masks.')
        names = [_name_of(s, i) for i, s in enumerate(images)] if names is None else \
            [os.path.splitext(os.path.basename(str(x)))[0] if x is not None else f'img_{i:04d}'
             for i, x in enumerate(names)]
        seen = set()
        for i, x in enumerate(names):  # unique names (they key flags.json)
            if x in seen:
                names[i] = x = f'{x}__{i}'
            seen.add(x)
        if pixsizes is None or np.isscalar(pixsizes):
            pixsizes = [pixsizes] * n
        pixsizes = [float(p) if p is not None and np.isfinite(p) and p > 0 else None
                    for p in pixsizes]
        if len(pixsizes) != n:
            raise ValueError(f'{n} images but {len(pixsizes)} pixsizes.')

        self.images, self.masks, self.names, self.pixsizes = images, masks, names, pixsizes
        self.ids = list(range(n)) if ids is None else list(ids)
        self.preview_width = preview_width
        self.cache = cv.DiskCache(cache_dir or DEFAULT_CACHE)
        self.flags_path = os.path.abspath(flags_path)
        self._lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 4))

        self.keys_img, self.keys_mask, self.shapes = [None] * n, [None] * n, [None] * n
        list(self.pool.map(self._refresh, range(n)))
        self._flags = self._load_flags()

    def __len__(self):
        return len(self.names)

    def _refresh(self, i):
        self.keys_img[i] = cv.source_key(self.images[i], 'img')
        self.keys_mask[i] = None if self.masks[i] is None else \
            cv.source_key(self.masks[i], 'mask' + cv.PALETTE_TAG)  # new colours -> new key
        self.shapes[i] = _shape_of(self.images[i])

    def update(self, i, image=None, mask=None):
        """Replace image and/or mask i (array or path). Press r in the page to reload."""
        if image is not None:
            self.images[i] = image
        if mask is not None:
            self.masks[i] = mask
        self._refresh(i)
        self.pool.submit(self.warm, i)

    # flags
    def _load_flags(self):
        if os.path.exists(self.flags_path):
            with open(self.flags_path) as f:
                return {k: True for k, v in json.load(f).items() if v}
        return {}

    def set_flag(self, i, value):
        name = self.names[i]
        with self._lock:
            if value:
                self._flags[name] = True
            else:
                self._flags.pop(name, None)
            os.makedirs(os.path.dirname(self.flags_path), exist_ok=True)
            tmp = self.flags_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(dict(sorted(self._flags.items())), f, indent=1)
            os.replace(tmp, self.flags_path)

    @property
    def flags(self):
        return [x for x in self.names if self._flags.get(x)]

    # rendering
    def image_file(self, i, size):
        width = {'thumb': cv.THUMB_WIDTH, 'preview': self.preview_width, 'full': None}[size]
        key = f'{self.keys_img[i]}_{size}{width or ""}'
        return self.cache.get_or_make(
            key, 'jpg',
            lambda: cv.encode_image(cv.to_uint8(cv.read_array(self.images[i])), width))

    def mask_file(self, i, size):
        if self.masks[i] is None:
            return None
        width = {'preview': self.preview_width, 'full': None}[size]
        key = f'{self.keys_mask[i]}_{size}{width or ""}'
        return self.cache.get_or_make(
            key, 'png', lambda: cv.encode_mask(cv.read_array(self.masks[i]), width))

    def outline_file(self, i, size):
        """Mask outlines, 2 px wide in the preview (~2 screen px when fitted) and at full res."""
        if self.masks[i] is None:
            return None
        width, thick = {'preview': (self.preview_width, 2), 'full': (None, 2)}[size]
        key = f'{self.keys_mask[i]}_outline_{size}{width or ""}_{thick}'
        return self.cache.get_or_make(
            key, 'png', lambda: cv.encode_outline(cv.read_array(self.masks[i]), width, thick))

    def pp_json(self, name, i):
        """Primary particles of method `name` in image i as JSON bytes (kept in memory;
        only particles centred inside an aggregate of the displayed mask)."""
        key = (name, i, self.keys_mask[i])
        out = self._pp_cache.get(key)
        if out is None:
            m = None if self.masks[i] is None else cv.read_array(self.masks[i])
            if m is not None and m.ndim == 3:
                m = m[..., 0]
            shapes = ppx.for_image(self.primaries[name][i], m)
            out = self._pp_cache[key] = json.dumps(shapes, separators=(',', ':')).encode()
        return out

    def warm(self, i):
        try:
            self.image_file(i, 'thumb')
            self.image_file(i, 'preview')
            self.mask_file(i, 'preview')
            self.outline_file(i, 'preview')
            for name in self.primaries:
                self.pp_json(name, i)
        except Exception as e:  # never kill the pool; the request will report it
            print(f'[atems.viewer] pre-warm failed for {self.names[i]}: {e}')

    def index(self):
        return [{'i': i, 'name': x, 'h': self.shapes[i][0], 'w': self.shapes[i][1],
                 'pixsize': self.pixsizes[i], 'v': self.keys_img[i][:12],
                 'mv': (self.keys_mask[i] or '')[:12], 'has_mask': self.masks[i] is not None,
                 'flag': bool(self._flags.get(x)), 'circ': bool(self.circles[i]),
                 'pp':[k for k, v in self.primaries.items() if v[i] is not None]}
                for i, x in enumerate(self.names)]


# -- open pages (for Viewer.wait) ---------------------------------------------------
class Presence:
    """
    Which viewer pages are open. Pages say hello on load, ping every 20 s and send
    bye when hidden/closed. A bye starts a grace period (a reload says hello again
    within it). Pages silent for `stale` s are dropped (browser crash, sleep);
    this is long because browsers throttle timers in background tabs.
    """

    def __init__(self, grace=4.0, stale=180.0):
        self.grace, self.stale = grace, stale
        self.pages = {}            # id -> last seen
        self.ever = False          # a page has been open at some point
        self.last_change = time.monotonic()
        self._lock = threading.Lock()

    def seen(self, pid):
        with self._lock:
            self.pages[pid] = time.monotonic()
            self.ever = True
            self.last_change = time.monotonic()

    def gone(self, pid):
        with self._lock:
            self.pages.pop(pid, None)
            self.last_change = time.monotonic()

    def all_closed(self):
        now = time.monotonic()
        with self._lock:
            for pid, t in list(self.pages.items()):
                if now - t > self.stale:
                    del self.pages[pid]
                    self.last_change = now
            return self.ever and not self.pages and now - self.last_change > self.grace


# -- HTTP ----------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    ds = None        # set per server (subclass)
    token = None
    presence = None
    IMMUTABLE = 'public, max-age=31536000, immutable'

    def log_message(self, *args):  # quiet
        pass

    def _send(self, code, body, ctype, cache='no-store'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), 'application/json')

    def _file(self, fn, ctype, cache=IMMUTABLE):
        with open(fn, 'rb') as f:
            self._send(200, f.read(), ctype, cache)

    def _index_arg(self, m, group=1):
        i = int(m.group(group))
        if not 0 <= i < len(self.ds):
            self._json({'error': 'no such image'}, 404)
            return None
        return i

    def do_GET(self):
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        flag = lambda k: q.get(k, '0') not in ('0', '', 'false')  # noqa: E731
        try:
            if url.path in ('/', '/index.html'):
                return self._file(os.path.join(STATIC, 'index.html'), 'text/html; charset=utf-8',
                                  'no-cache')
            if url.path == '/index':
                return self._json(self.ds.index())
            if url.path == '/_atems_viewer':
                return self._json({'token': self.token})
            m = re.fullmatch(r'/img/(\d+)', url.path)
            if m:
                i = self._index_arg(m)
                if i is not None:
                    size = 'full' if flag('full') else 'thumb' if flag('thumb') else 'preview'
                    self._file(self.ds.image_file(i, size), 'image/jpeg')
                return
            m = re.fullmatch(r'/(mask|outline)/(\d+)', url.path)
            if m:
                i = self._index_arg(m, 2)
                if i is not None:
                    make = self.ds.mask_file if m.group(1) == 'mask' else self.ds.outline_file
                    fn = make(i, 'full' if flag('full') else 'preview')
                    if fn is None:
                        return self._json({'error': 'no mask'}, 404)
                    self._file(fn, 'image/png')
                return
            m = re.fullmatch(r'/pp/(\d+)', url.path)
            if m:
                i = self._index_arg(m)
                if i is not None:
                    name = q.get('m', '')
                    if name not in self.ds.primaries:
                        return self._json({'error': f'no primaries {name!r}'}, 404)
                    self._send(200, self.ds.pp_json(name, i), 'application/json', 'no-cache')
                return
            m = re.fullmatch(r'/circ/(\d+)', url.path)
            if m:
                i = self._index_arg(m)
                if i is not None:
                    self._json(self.ds.circles[i] or [])
                return
            self._json({'error': 'not found'}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # browser cancelled (e.g. a prefetch)
        except Exception as e:
            try:
                self._json({'error': f'{type(e).__name__}: {e}'}, 500)
            except OSError:
                pass

    def do_POST(self):
        path = urlsplit(self.path).path
        if path in ('/hello', '/ping', '/bye'):
            # body: "<page id> <server token>"; pages left open from an earlier viewer
            # on the same port send another (or no) token and are ignored.
            body = self.rfile.read(int(self.headers.get('Content-Length', 0)))[:128].decode(
                'ascii', 'replace').split()
            if len(body) == 2 and body[1] == self.token:
                (self.presence.gone if path == '/bye' else self.presence.seen)(body[0])
            return self._send(204, b'', 'text/plain')
        if path != '/flag':
            return self._json({'error': 'not found'}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            i, value = int(body['i']), bool(body['flag'])
        except Exception as e:
            return self._json({'error': f'bad request: {e}'}, 400)
        if not 0 <= i < len(self.ds):
            return self._json({'error': 'no such image'}, 404)
        self.ds.set_flag(i, value)
        self._json({'name': self.ds.names[i], 'flag': value, 'n_flagged': len(self.ds.flags)})


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two servers share a port

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _port_taken(port):
    """Something already answers on the port (e.g. `python -m http.server` on 0.0.0.0,
    which on Windows does not stop a bind to 127.0.0.1)."""
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(('127.0.0.1', port)) == 0


def _serve(handler, preferred):
    """Bind the first free port from `preferred` (then any) and return the server."""
    for port in list(range(preferred, preferred + 20)) + [0]:
        if port and _port_taken(port):
            continue
        try:
            return _Server(('127.0.0.1', port), handler)
        except OSError:
            continue
    raise RuntimeError('No free port for the viewer.')


def _is_ours(url, token):
    import urllib.request
    try:
        with urllib.request.urlopen(url + '_atems_viewer', timeout=3) as r:
            return json.loads(r.read()).get('token') == token
    except Exception:
        return False


# -- public API ------------------------------------------------------------------
class Viewer:
    """
    Handle for a running viewer: .url, .flags, .flagged_indices, .show(), .wait() and
    .stop() (aliases .close() and .exit()).
    """

    def __init__(self, ds, server, thread, url, presence=None):
        self.dataset, self._server, self._thread, self.url = ds, server, thread, url
        self.presence = presence or Presence()
        self.running = True

    @property
    def flags(self):
        """Flagged image names (also persisted in flags.json)."""
        return self.dataset.flags

    @property
    def flagged_indices(self):
        """Flagged images as indices into the input list (img_id for Aggs.view)."""
        f = set(self.flags)
        return [self.dataset.ids[i] for i, x in enumerate(self.dataset.names) if x in f]

    def update(self, i, image=None, mask=None):
        """Replace image/mask i; press r in the page to reload the index."""
        self.dataset.update(i, image, mask)

    def show(self, height=750):
        """Embed the viewer in the notebook output (IFrame)."""
        from IPython.display import IFrame
        return IFrame(self.url, width='100%', height=height)

    def open(self):
        """Open the viewer in the default web browser."""
        webbrowser.open(self.url)

    def wait(self, stop=True):
        """
        Block until every viewer page (browser tab or .show() frame) is closed,
        then stop the server (stop=True). Reloading the page does not count as
        closing. Interrupt (Ctrl+C / the Jupyter stop button) to return early.
        Returns the flagged indices.
        """
        print(f'[atems.viewer] waiting for the viewer page to close ({self.url}); '
              'interrupt to stop early.')
        try:
            while self.running and not self.presence.all_closed():
                time.sleep(0.25)
            print('[atems.viewer] page closed.')
        except KeyboardInterrupt:
            print('[atems.viewer] interrupted.')
        finally:
            if stop:
                self.stop()
        return self.flagged_indices

    def stop(self):
        """Shut down the server (safe to call twice). Aliases: close(), exit()."""
        if not self.running:
            return
        self.running = False
        self._server.shutdown()
        self._server.server_close()
        self.dataset.pool.shutdown(wait=False, cancel_futures=True)
        print(f'[atems.viewer] stopped ({len(self.flags)} flagged).')

    close = exit = stop

    def __repr__(self):
        return f'<Viewer {self.url} | {len(self.dataset)} images, {len(self.flags)} flagged>'

    def _repr_html_(self):
        return (f'Viewer at <a href="{self.url}" target="_blank">{self.url}</a> '
                f'({len(self.dataset)} images, {len(self.flags)} flagged). '
                f'Embed with <code>.show()</code>.')


def _common_dir(paths):
    dirs = {os.path.dirname(os.path.abspath(os.fspath(p))) for p in paths
            if isinstance(p, (str, os.PathLike))}
    return dirs.pop() if len(dirs) == 1 else None


def view(images, masks=None, *, pixsizes=None, names=None, ids=None, flags_path=None,
         flags_dir=None, port=8765, cache_dir=None, preview_width=cv.PREVIEW_WIDTH,
         open_browser=False, prewarm=True, primaries=None, circles=None):
    """
    Browse images (+ masks) in a local web viewer, served from a background thread.

        viewer = atems.view(imgs, seg, pixsizes=pixsizes, names=fns)
        viewer.show()               # embed in the notebook, or open viewer.url
        viewer.flagged_indices      # images flagged with 'f'

    images   : list of arrays or paths (TIFF/PNG/JPG/NPY), a folder, an ImageSet
               from tools.load_imgs (gives pixsizes and names too), or an Aggs
               (same as aggs.view()).
    masks    : list matched by position (arrays, paths or None), or a SegResult
               (labeled images if present, else binary). Binary masks are drawn
               in one colour, integer labels in one colour per label.
    pixsizes : nm/pixel (scalar or per image) -> scale bar.
    names    : ids written to flags.json (default: file stems, else img_0000).
    flags_path : where flags are saved (default: flags.json next to the image
               files, else in the working directory).
    primaries : primary particles, shaded instead of the aggregates with the
               Shade toggle (key p). A uSAMY SegResult (pp.seg_usamy),
               a list with one entry per image (Hough (centers, radii), uSAMY
               records or a label image), or a dict {name: one of these} to
               switch between methods. Only particles centred inside a mask
               region are shown. With an Aggs, also 'kook' / 'hough_simple' /
               'usamy'.
    circles  : per-aggregate circles (Circles toggle, key c), one list per image
               of records {x, y, da, dp, Rg} (centre and radii in pixels; keys
               optional): da amber, dp black, Rg black dashed, as in aggs.show().
               With an Aggs: the columns to draw, default ('da', 'dp').
    """
    if hasattr(images, 'labels') and hasattr(images, 'df'):  # Aggs
        kw = {} if circles is None else {'circles': circles}
        return images.view(flags_path=flags_path, port=port, cache_dir=cache_dir,
                           preview_width=preview_width, open_browser=open_browser,
                           prewarm=prewarm, primaries=primaries, **kw)
    if hasattr(images, '_fields') and 'pixsizes' in images._fields:  # ImageSet
        pixsizes = images.pixsizes if pixsizes is None else pixsizes
        names = images.fnames if names is None else names
        flags_dir = flags_dir or _common_dir(images.fnames)
        images = images.imgs
    if isinstance(images, (str, os.PathLike)) and os.path.isdir(images):
        fd = os.fspath(images)
        images = sorted(os.path.join(fd, f) for f in os.listdir(fd)
                        if f.lower().endswith(IMAGE_EXT))
    # File names of the images (from the loaders, or the paths themselves), used
    # to match a named SegResult and primaries by name instead of position.
    img_names = names_of(images)
    if img_names is None and isinstance(images, (list, tuple)) and images and \
            all(isinstance(f, (str, os.PathLike)) for f in images):
        img_names = [os.fspath(f) for f in images]
    names = img_names if names is None else names
    if type(masks).__name__ == 'SegResult':
        idx = match_names(img_names, masks.fnames, 'masks') if img_names and masks.fnames else None
        masks = take(masks.labeled if masks.is_instance else masks.binary, idx)
    if primaries is not None and img_names:
        primaries = ppx.normalize(primaries, len(images), fnames=img_names)
    if isinstance(images, np.ndarray) and images.ndim == 2:
        images, masks = [images], (None if masks is None else [masks])
    images = list(images)
    if flags_path is None:
        flags_dir = flags_dir or _common_dir(images) or os.getcwd()
        flags_path = os.path.join(flags_dir, 'flags.json')

    t0 = time.time()
    ds = Dataset(images, masks, names, pixsizes, ids, flags_path, cache_dir, preview_width,
                 primaries=primaries, circles=circles)
    token = os.urandom(8).hex()
    presence = Presence()
    handler = type('Handler', (_Handler,), {'ds': ds, 'token': token, 'presence': presence})
    server = _serve(handler, port)
    actual = server.server_address[1]
    if actual != port:
        print(f'[atems.viewer] port {port} is in use; using {actual}.')
    thread = threading.Thread(target=server.serve_forever, daemon=True, name='atems-viewer')
    thread.start()
    url = f'http://127.0.0.1:{actual}/'
    if not _is_ours(url, token):
        server.shutdown()
        server.server_close()
        raise RuntimeError(f'Another program answers at {url}; try view(..., port=<other>).')
    if prewarm:
        for i in range(len(ds)):
            ds.pool.submit(ds.warm, i)
    print(f'[atems.viewer] {len(ds)} images at {url} (startup {time.time() - t0:.1f} s; '
          f'flags -> {ds.flags_path})')
    v = Viewer(ds, server, thread, url, presence)
    if open_browser:
        v.open()
    return v
