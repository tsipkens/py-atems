"""
Label colours shared by the static figures (tools.plot, tools.image) and the browser
viewer (masks and primaries). No dependencies, so every module can import it.
"""

# Bright but not neon: pink, blue, green, violet, orange, cyan, lime, indigo, teal, red.
# Every pair differs by CIEDE2000 >= 17, neighbours in the cycle by >= 18, and every
# colour by >= 20 from the black Rg and dp and the amber da annotations. Not fully
# colourblind-safe (no 10-colour set is); use colors='okabe_ito' for that.
# CHANGED: previously an Okabe-Ito subset (now 'okabe_ito_subset'), before that 'legacy';
# the viewer used 255 golden-ratio hues.
PALETTE = ['#F0388C', '#1E90FF', '#2ECC71', '#A24DE8', '#FF7A2F',
           '#22C7D6', '#C0D640', '#3F4FC4', '#14A08A', '#D7263D']


def hex_to_rgb(color):
    """'#RRGGBB' -> (r, g, b) in 0-255."""
    c = color.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


PALETTE_RGB = [hex_to_rgb(c) for c in PALETTE]
