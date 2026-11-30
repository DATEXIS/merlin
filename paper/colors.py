"""University style-guide colors, for consistent use across paper figures.

Each entry keeps the full spec (CMYK/RGB/Pantone/HKS/RAL) as a comment next
to the hex value actually used in matplotlib -- useful if a designer or
print shop asks for the non-hex codes.

These are the university's brand colors, not necessarily THE palette for
every figure -- they're strong/saturated by design (made to work on a
letterhead or a title slide), which is often too intense for a dense data
visualization with several colors next to each other. Use `tint()` below to
soften a color toward white before dropping it into a plot; how much
depends on the figure, so there's no single "right" amount.

Usage:
    from paper.colors import BLUE, YELLOW, tint
    majority_color = tint(BLUE, 0.5)
    tail_color = tint(YELLOW, 0.15)
"""

# Neutral
ANTHRACITE = "#555555"  # CMYK 0/0/0/80, RGB 85/85/85, Pantone PAN 425 C, HKS 93K, RAL 7012

# Warm tones
YELLOW = "#ffc900"  # CMYK 0/25/100/0, RGB 255/201/0, Pantone 124 C, HKS 4K, RAL 1023
RED = "#ea3b07"     # CMYK 0/85/100/0, RGB 234/59/7, Pantone 179 C, HKS 12K, RAL 2002

# Cool tones
TEAL = "#00a0aa"  # CMYK 100/0/40/0, RGB 0/160/170, Pantone 7467 C, HKS 51K, RAL 5018
BLUE = "#004282"  # CMYK 100/70/0/25, RGB 0/66/130, Pantone 7687 C, HKS 42K, RAL 5010

PALETTE = {
    "anthracite": ANTHRACITE,
    "yellow": YELLOW,
    "red": RED,
    "teal": TEAL,
    "blue": BLUE,
}


def tint(hex_color: str, amount: float = 0.4) -> str:
    """Lighten `hex_color` toward white by `amount` (0 = unchanged, 1 =
    white). The brand colors above are quite strong for dense plots --
    reach for this instead of picking an arbitrary new hex code when a
    color needs to be softer."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r = round(r + (255 - r) * amount)
    g = round(g + (255 - g) * amount)
    b = round(b + (255 - b) * amount)
    return f"#{r:02x}{g:02x}{b:02x}"


def shade(hex_color: str, amount: float = 0.4) -> str:
    """Darken `hex_color` toward black by `amount` (0 = unchanged, 1 =
    black) -- the opposite of tint(), for when a color reads too light/washed
    out rather than too strong (e.g. YELLOW on a white background)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r = round(r * (1 - amount))
    g = round(g * (1 - amount))
    b = round(b * (1 - amount))
    return f"#{r:02x}{g:02x}{b:02x}"
