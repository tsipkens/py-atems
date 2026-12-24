"""
Console output shared by every method: a header naming the method and its
settings, then a progress bar that ends in DONE.

    ■ k-means  │  Aggregate segmentation
      Config    km.v6.1
      Device    CPU, 4 threads
      Input     12 images, 0.5–1.2 nm/px
      ━━━━━━━━━━━━━━━━━━━━━━━━━  100%  12/12  00:08  DONE

Usage:

    header('PCM', {'Config': 'v1.s'}, kind='pp')
    for x in tqdm2(items):
        ...

Steps without a bar end with textdone(). The colour and subtitle follow from kind
(see KINDS), so they are the same for all methods of a kind. Rows are, in this
order and only where they apply: Target, Model, Config, Device, Options, Input.
"""

import sys

import numpy as np
from tqdm import tqdm

# ANSI colour codes.
GREEN = "\033[92m"
BLUE = "\033[96m"
YELLOW = "\033[93m"
PINK = "\033[95m"
GRAY = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Header colour and subtitle by kind of step (loading and writing have no subtitle).
KINDS = {'seg': (BLUE, 'Aggregate segmentation'),
         'pp': (PINK, 'Primary particle sizing'),
         'detect': (YELLOW, 'Bounding box detection'),
         'io': (GREEN, None)}

BAR_WIDTH = 25
LABEL_WIDTH = 10
GAP = '\n\n'  # two blank lines after each step

# Replacements where the output cannot show a character (e.g. cp1252 pipes on Windows).
_PLAIN = {'■': '#', '│': '|', '━': '#', '–': '-'}


def _plain(txt, stream=None):
    """txt with any characters the stream (default stdout) cannot encode replaced."""
    enc = getattr(sys.stdout if stream is None else stream, 'encoding', None) or 'ascii'
    out = []
    for ch in txt:
        try:
            ch.encode(enc)
        except (UnicodeEncodeError, LookupError):
            ch = _PLAIN.get(ch, '?')
        out.append(ch)
    return ''.join(out)


def header(name, rows=None, kind='io', subtitle=None):
    """
    Print the header of a step: coloured name, subtitle (default: that of kind)
    and one line per item of rows ({label: value}; None values are left out).
    """
    colour, default = KINDS[kind]
    subtitle = subtitle or default
    lines = [f'{colour}■ {BOLD}{name}{RESET}' + (f'  │  {subtitle}' if subtitle else '')]
    lines += [f'  {label:<{LABEL_WIDTH}}{value}' for label, value in (rows or {}).items()
              if value is not None]
    print(_plain('\n'.join(lines)), flush=True)


def describe_input(n, pixsizes=None, what='image'):
    """Text for the Input row, e.g. '12 images, 0.5–1.2 nm/px' (unknown sizes left out)."""
    txt = f'{n} {what}{"" if n == 1 else "s"}'
    try:
        p = np.array([x for x in np.ravel(np.asarray(pixsizes, dtype=object)) if x is not None],
                     dtype=float)
    except (TypeError, ValueError):  # only a label: leave input checks to the methods
        return txt
    p = p[np.isfinite(p)]
    if p.size:
        lo, hi = f'{p.min():.3g}', f'{p.max():.3g}'
        txt += f', {lo if lo == hi else f"{lo}–{hi}"} nm/px'
    return txt


def describe_threads(n):
    """Text for the Device row of a CPU method."""
    return f'CPU, {n} thread{"" if n == 1 else "s"}'


def describe_ort(session):
    """Text for the Device row of an onnxruntime session (the provider in use)."""
    return session.get_providers()[0].replace('ExecutionProvider', '')


def describe_torch(device=None):
    """Text for the Device row of a torch model; device=None is CUDA if available, else CPU."""
    try:
        import torch
        device = str(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if device.startswith('cuda'):
            return f'{device.upper()}, {torch.cuda.get_device_name(device)}'
    except Exception:  # only a label: the model itself reports a missing torch or device
        if device is None:
            return None
    return str(device).upper()


class tqdm2(tqdm):
    """
    tqdm with a compact coloured bar, indented to sit under a header(). Blue
    while running; green and ending in DONE when complete, followed by GAP.

    Writes to stdout (tqdm's default is stderr) so bars stay in order with the
    headers around them; Jupyter/VS Code interleave the two streams.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('file', sys.stdout)
        super().__init__(*args, **kwargs)

    def format_meter(self, n, total, elapsed, **kwargs):
        if total == 0:
            return f'  {GRAY}Nothing to process{RESET}'
        if total is None:
            return '  ' + super().format_meter(n, total, elapsed, **kwargs)

        frac = min(n / total, 1)
        done = frac >= 1
        filled = int(BAR_WIDTH * frac)
        full = _plain('━', getattr(self, 'fp', None))
        empty = '-' if full == '#' else full
        bar = ((GREEN if done else BLUE) + full * filled
               + GRAY + empty * (BAR_WIDTH - filled) + RESET)

        # Fractional n (sub-steps, e.g. candidates within an image): show whole items done.
        count = int(n + 1e-9) if isinstance(n, float) else n
        txt = f'  {bar}  {int(100 * frac):3d}%  {count}/{total}  {self.format_interval(elapsed)}'
        if done:
            return f'{txt}  {GREEN}DONE{RESET}'
        left = self.format_interval(elapsed * (1 - frac) / frac) if frac > 0 else '??:??'
        return f'{txt}  {GRAY}{left} left{RESET}'

    def close(self):
        is_open = not getattr(self, 'disable', True)
        super().close()
        if is_open and self.leave:
            self.fp.write(GAP)
            self.fp.flush()


def textdone():
    """End a step that has no progress bar."""
    print(f'  {GREEN}DONE{RESET}{GAP}', flush=True)


def textwarn(txt):
    """A warning after a step, in yellow."""
    print(_plain(f'  {YELLOW}{txt}{RESET}{GAP}'), flush=True)


def textblue(txt):
    print('\r' + BLUE + str(txt) + RESET + '\n')
