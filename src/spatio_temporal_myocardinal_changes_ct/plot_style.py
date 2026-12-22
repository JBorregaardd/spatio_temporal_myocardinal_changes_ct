"""The shared plot style of the repository.

Every figure has a white background, no title (the figure caption says what it shows), large axis labels, tick labels
and legends in Helvetica (or the closest font installed, see ``FONTS``), is cropped tightly when saved and takes its
colours from the light spring palette ``SPRING``. Call ``apply_style()`` once before making a figure; scripts outside
``src`` first add ``<repo>/src`` to ``sys.path``.

The palette order was checked with the colour checks of the dataviz skill (OKLab ΔE ×100 under simulated protan and
deutan vision, Machado 2009): every adjacent pair is at least 8.6 apart for colour-blind readers and 19.2 for
others, and the first three colours also pass when all pairs are compared, so a figure with up to three groups (or a
scatter plot) should use ``PALETTE[:3]``. The colours are light, so most stay below 3:1 contrast to white: give marks a
direct label, a legend entry or an outline in the full colour, and fill areas with ``light(color)``.
"""

import matplotlib as mpl
from matplotlib import cycler, font_manager
from matplotlib.colors import to_hex, to_rgb

SPRING = {
    "sky": "#4a9fd8",
    "blossom": "#e0789a",
    "leaf": "#6daf4b",
    "lilac": "#9b7fd1",
    "daffodil": "#d9a521",
    "mint": "#3fb59a",
    "apricot": "#ee9055",
}
PALETTE = list(SPRING.values())
BACKGROUND = "#ffffff"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
AXIS_COLOR = "#bbbbbb"
GRID_COLOR = "#eeeeee"
FONT_SIZE = 12
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 13
DPI = 300
PAD_INCHES = 0.03
FONTS = ["Helvetica", "Arial", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans"]

STYLE = {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "savefig.facecolor": BACKGROUND,
    "savefig.transparent": False,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": PAD_INCHES,
    "font.sans-serif": FONTS,
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "font.size": FONT_SIZE,
    "text.color": TEXT_COLOR,
    "axes.labelsize": LABEL_SIZE,
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlesize": LABEL_SIZE,
    "axes.edgecolor": AXIS_COLOR,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=PALETTE),
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "xtick.color": AXIS_COLOR,
    "ytick.color": AXIS_COLOR,
    "xtick.labelcolor": TEXT_COLOR,
    "ytick.labelcolor": TEXT_COLOR,
    "legend.fontsize": LEGEND_SIZE,
    "legend.title_fontsize": LEGEND_SIZE,
    "legend.frameon": False,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.6,
}


def installed_fonts() -> list[str]:
    """The fonts of ``FONTS`` installed on this machine, in order (DejaVu Sans comes with matplotlib)."""
    names = {font.name for font in font_manager.fontManager.ttflist}
    return [font for font in FONTS if font in names]


def apply_style() -> None:
    """Set the repository's plot style (``STYLE``) for every figure made after the call.

    The font family is the list of installed ``FONTS``, so a character missing from Helvetica (e.g. an arrow) is taken
    from the next font that has it.
    """
    mpl.rcParams.update(STYLE | {"font.family": installed_fonts()})


def light(color: str, amount: float = 0.55) -> str:
    """A lighter tint of a colour, mixed with white, for filled areas such as boxes and bars.

    Args:
        color: Any matplotlib colour, e.g. a value of ``SPRING``.
        amount: Share of white, from 0 (the colour itself) to 1 (white).

    Returns:
        The tint as a hex string.
    """
    return to_hex([channel + (1 - channel) * amount for channel in to_rgb(color)])
