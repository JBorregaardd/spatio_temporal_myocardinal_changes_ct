"""Tests for the shared plot style."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402

from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    ALL_COLOR,
    BACKGROUND,
    DIVERGING_CMAP,
    FLAGGED_COLOR,
    HUES,
    LABEL_SIZE,
    LEGEND_SIZE,
    MISSING_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    PALETTE,
    SEQUENTIAL_CMAP,
    apply_style,
    light,
)


def luminance(color: object) -> float:
    """Relative luminance (WCAG) of a matplotlib colour."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return float(np.dot([0.2126, 0.7152, 0.0722], linear))


def test_apply_style_sets_white_background_sizes_and_palette() -> None:
    apply_style()
    fig, ax = plt.subplots()
    assert to_hex(fig.get_facecolor()) == BACKGROUND == "#ffffff"
    assert to_hex(ax.get_facecolor()) == BACKGROUND
    assert plt.rcParams["savefig.facecolor"] == BACKGROUND
    assert plt.rcParams["axes.labelsize"] == LABEL_SIZE
    assert plt.rcParams["legend.fontsize"] == LEGEND_SIZE
    assert plt.rcParams["savefig.bbox"] == "tight"
    assert plt.rcParams["font.sans-serif"][0] == "Helvetica"
    assert [to_hex(color) for color in plt.rcParams["axes.prop_cycle"].by_key()["color"]] == PALETTE
    assert plt.get_cmap(DIVERGING_CMAP.name) is not None
    assert ax.imshow(np.eye(2)).get_cmap().name == SEQUENTIAL_CMAP.name
    plt.close(fig)


def test_light_mixes_with_white() -> None:
    assert light("#000000", 0.5) == "#808080"
    assert light(PALETTE[0], 0.0) == PALETTE[0]
    assert light(PALETTE[0], 1.0) == "#ffffff"


def test_group_colours_have_fixed_meanings() -> None:
    assert PALETTE == list(HUES.values())
    assert len(set(PALETTE)) == len(PALETTE)
    assert NORMAL_COLOR == PALETTE[0] == HUES["blue"]
    assert FLAGGED_COLOR == PALETTE[1] == HUES["vermilion"]
    assert ALL_COLOR == MUTED_COLOR
    assert ALL_COLOR not in PALETTE


def test_diverging_cmap_is_blue_grey_vermilion_and_symmetric() -> None:
    low, middle, high = (np.array(DIVERGING_CMAP(t)[:3]) for t in (0.0, 0.5, 1.0))
    assert low[2] > low[0]
    assert high[0] > high[2]
    assert np.ptp(middle) < 0.01
    for distance in np.linspace(0.05, 0.5, 10):
        below, above = luminance(DIVERGING_CMAP(0.5 - distance)), luminance(DIVERGING_CMAP(0.5 + distance))
        assert abs(below - above) < 0.03


def test_sequential_cmap_gets_darker() -> None:
    values = [luminance(SEQUENTIAL_CMAP(t)) for t in np.linspace(0, 1, 50)]
    assert all(np.diff(values) < 0)


def test_cmaps_draw_missing_values_grey() -> None:
    for cmap in (DIVERGING_CMAP, SEQUENTIAL_CMAP):
        assert to_hex(cmap(np.nan)) == MISSING_COLOR
