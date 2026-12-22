"""Tests for the shared plot style."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from spatio_temporal_myocardinal_changes_ct.plot_style import (  # noqa: E402
    BACKGROUND,
    LABEL_SIZE,
    LEGEND_SIZE,
    PALETTE,
    apply_style,
    light,
)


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
    plt.close(fig)


def test_light_mixes_with_white() -> None:
    assert light("#000000", 0.5) == "#808080"
    assert light(PALETTE[0], 0.0) == PALETTE[0]
    assert light(PALETTE[0], 1.0) == "#ffffff"
