"""Console helpers: coloured progress bar and status text."""

import sys

from tqdm import tqdm

# ANSI colour codes.
GREEN = "\033[92m"
BLUE = "\033[96m"
GRAY = "\033[30m"
RESET = "\033[0m"


class tqdm2(tqdm):
    """
    tqdm with a compact coloured bar (blue while running, green when done).

    Writes to stdout (tqdm's default is stderr) so bars stay in order with the
    print() labels around them; Jupyter/VS Code interleave the two streams.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('file', sys.stdout)
        super().__init__(*args, **kwargs)

    @property
    def _block(self):
        # '█' cannot be written to e.g. a cp1252 console or redirected stdout on
        # Windows (UnicodeEncodeError); fall back to '#' there.
        enc = getattr(getattr(self, 'fp', None), 'encoding', None) or 'ascii'
        try:
            '█'.encode(enc)
            return '█'
        except (UnicodeEncodeError, LookupError):
            return '#'

    def format_meter(self, n, total, elapsed, **kwargs):
        if not total:
            return super().format_meter(n, total, elapsed, **kwargs)

        frac = n / total
        filled = int(25 * frac)
        colour = GREEN if frac >= 1 else BLUE
        b = self._block
        bar = colour + b * filled + RESET + GRAY + b * (25 - filled) + RESET

        rate = n / elapsed if elapsed > 0 else 0
        remaining = self.format_interval((total - n) / rate) if rate > 0 else "??:??"
        # Fractional n (sub-steps, e.g. candidates within an image): show whole items done.
        count = int(n + 1e-9) if isinstance(n, float) else n
        return (f"{100 * frac:3.0f}%|{bar}| [{count}/{total}] "
                f"[{self.format_interval(elapsed)}<{remaining}]")


def textdone():
    print('\r' + GREEN + 'DONE!' + RESET + '\n')


def textblue(txt):
    print('\r' + BLUE + str(txt) + RESET + '\n')
