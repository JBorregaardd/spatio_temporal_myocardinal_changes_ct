"""The shared plot style of the repository.

Every figure has a white background, no title (the figure caption says what it shows), large axis labels, tick labels
and legends in Helvetica (or the closest font installed, see ``FONTS``), is cropped tightly when saved and takes all
its colours from this module, so the figures of the thesis look like one set:

* ``PALETTE``: six categorical hues (``HUES``: blue, vermilion, ochre, teal, plum, green), taken in this order.
* Colours with a fixed meaning: ``NORMAL_COLOR`` (blue) for the group a figure compares with (normal EF, no LVH, kept
  scans, the cohort after removal), ``FLAGGED_COLOR`` (vermilion) for the group it singles out (low EF, LVH, excluded
  scans, removed subjects) and ``ALL_COLOR`` (grey) for the whole cohort before such a split.
* Neutrals: ``TEXT_COLOR`` for text, ``MUTED_COLOR`` for references (identity and zero lines, the true value),
  ``AXIS_COLOR`` and ``GRID_COLOR`` for the axes, ``MISSING_COLOR`` for cells without data.
* Colour maps from the same blue and vermilion: ``DIVERGING_CMAP`` (blue - light grey - vermilion) for signed changes
  and differences, ``SEQUENTIAL_CMAP`` (white - blue) for magnitudes.

Call ``apply_style()`` once before making a figure; scripts outside ``src`` first add ``<repo>/src`` to ``sys.path``.

The hues were chosen in OKLCH at a similar weight (lightness 0.52-0.74, chroma 0.10-0.15), dark enough for thin lines
on white paper, and checked with the colour checks of the dataviz skill (OKLab ΔE ×100 under simulated protan and
deutan vision, Machado 2009): every adjacent pair is at least 12.6 apart for colour-blind readers and 17.3 for others,
and the first three also pass when all pairs are compared, also against the grey references, so a figure with up to
three groups (or a scatter plot) should use ``PALETTE[:3]``. Only ochre is below 3:1 contrast to white: give its marks
a legend entry or an outline. The colour maps are interpolated in OKLab; both arms of ``DIVERGING_CMAP`` have the same
lightness at the same distance from zero, so a change of +x% and -x% look equally strong.
"""

import matplotlib as mpl
from matplotlib import cycler, font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

HUES = {
    "blue": "#2d6bab",
    "vermilion": "#d05f43",
    "ochre": "#d3a329",
    "teal": "#34a08e",
    "plum": "#864a81",
    "green": "#5a9147",
}
PALETTE = list(HUES.values())
BACKGROUND = "#ffffff"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
AXIS_COLOR = "#bbbbbb"
GRID_COLOR = "#eeeeee"
MISSING_COLOR = "#c8c8c8"
NORMAL_COLOR = HUES["blue"]
FLAGGED_COLOR = HUES["vermilion"]
ALL_COLOR = MUTED_COLOR
DIVERGING_COLORS = [
    "#193d6b",
    "#285990",
    "#3876b7",
    "#6495ca",
    "#8fb5dc",
    "#c2d5e9",
    "#f5f5f5",
    "#eacbc1",
    "#dca18f",
    "#cb7863",
    "#b84c37",
    "#923427",
    "#6d1c19",
]
SEQUENTIAL_COLORS = ["#f4f9fe", "#d8e7f5", "#bbd4ed", "#99bcdf", "#6c99c9", "#3e77b3", "#265992", "#1b406d", "#11284b"]
DIVERGING_CMAP = LinearSegmentedColormap.from_list("style_diverging", DIVERGING_COLORS).with_extremes(bad=MISSING_COLOR)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("style_sequential", SEQUENTIAL_COLORS).with_extremes(
    bad=MISSING_COLOR
)
FONT_SIZE = 12
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 13
DPI = 300
PAD_INCHES = 0.03
PAGE_WIDTH_INCHES = 6.3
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
    "image.cmap": SEQUENTIAL_CMAP.name,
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
    from the next font that has it. ``DIVERGING_CMAP`` and ``SEQUENTIAL_CMAP`` are registered under their names, and an
    image without a colour map gets ``SEQUENTIAL_CMAP``.
    """
    for cmap in (DIVERGING_CMAP, SEQUENTIAL_CMAP):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)
    mpl.rcParams.update(STYLE | {"font.family": installed_fonts()})


def font_scale(figure_width: float) -> float:
    """How much larger text must be in a figure wider than the page, so it keeps the style's size once printed.

    Args:
        figure_width: Width of the figure in inches.

    Returns:
        ``figure_width / PAGE_WIDTH_INCHES``, at least 1.
    """
    return max(1.0, figure_width / PAGE_WIDTH_INCHES)


def scaled_fonts(figure_width: float) -> dict[str, float]:
    """The style's font sizes scaled by ``font_scale``, as rcParams for ``plt.rc_context``.

    A figure is shrunk to the page width in the report, so a wide figure needs larger text. Use as
    ``with plt.rc_context(scaled_fonts(width)):`` around making and saving the figure, and read sizes of other text
    (e.g. values written in cells) from ``plt.rcParams["font.size"]`` inside it.

    Args:
        figure_width: Width of the figure in inches.

    Returns:
        rcParams with the scaled font, label, tick and legend sizes.
    """
    scale = font_scale(figure_width)
    return {
        "font.size": FONT_SIZE * scale,
        "axes.labelsize": LABEL_SIZE * scale,
        "axes.titlesize": LABEL_SIZE * scale,
        "xtick.labelsize": TICK_SIZE * scale,
        "ytick.labelsize": TICK_SIZE * scale,
        "legend.fontsize": LEGEND_SIZE * scale,
        "legend.title_fontsize": LEGEND_SIZE * scale,
    }


def light(color: str, amount: float = 0.6) -> str:
    """A lighter tint of a colour, mixed with white, for filled areas such as boxes and bars.

    Args:
        color: Any matplotlib colour, e.g. a value of ``PALETTE``.
        amount: Share of white, from 0 (the colour itself) to 1 (white).

    Returns:
        The tint as a hex string.
    """
    return to_hex([channel + (1 - channel) * amount for channel in to_rgb(color)])
