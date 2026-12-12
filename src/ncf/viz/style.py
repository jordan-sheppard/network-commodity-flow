"""Shared visual style: palette, series assignment, and axis chrome.

Colors come from a validated categorical palette (CVD-safe in this order for adjacent series;
checked with the dataviz validator). Four of the slots are below 3:1 contrast on white, so
identity is never carried by color alone: every series also gets a distinct marker shape and
a legend entry.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots, in fixed order (never cycled; a 9th series is an error, not a new hue).
SERIES_COLORS = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
# Secondary encoding paired with each slot, so series stay distinct without color.
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

# Chrome & ink.
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Single-hue sequential ramp (blue, light -> dark) for magnitudes such as capacity added or
# edge utilization. Starts at step 200 so the smallest nonzero value still reads on white.
SEQUENTIAL_STEPS = (
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
)

LINE_WIDTH = 2.0
MARKER_SIZE = 7.0  # points; with the surface ring this renders at roughly 10px
REFERENCE_DASHES = (6.0, 4.0)


class TooManySeriesError(Exception):
    """More series than palette slots; facet or fold the tail instead of inventing hues."""


@dataclass(frozen=True)
class SeriesStyle:
    """How one named series (e.g. a solver) is drawn, identically in every chart."""

    color: str
    marker: str


def series_styles(names: Sequence[str]) -> dict[str, SeriesStyle]:
    """Assign palette slots to series in the given order.

    The order should be stable for an experiment (e.g. the config's solver order), so a
    solver keeps its color across every chart, whatever subset a chart shows.

    Raises:
        TooManySeriesError: If there are more than 8 series.
    """
    if len(names) > len(SERIES_COLORS):
        raise TooManySeriesError(
            f"{len(names)} series but only {len(SERIES_COLORS)} palette slots; facet the "
            "chart or fold the extra series into 'Other'."
        )
    return {name: SeriesStyle(SERIES_COLORS[i], SERIES_MARKERS[i]) for i, name in enumerate(names)}


def sequential_cmap() -> LinearSegmentedColormap:
    """The one-hue sequential colormap for magnitudes."""
    return LinearSegmentedColormap.from_list("ncf_blue", list(SEQUENTIAL_STEPS))


def style_axes(ax: Axes, *, grid_axis: Literal["both", "x", "y"] = "y") -> None:
    """Recessive chrome: hairline solid grid and axes, secondary ink for ticks and labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.title.set_color(INK)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
