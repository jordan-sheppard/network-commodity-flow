"""Draw the network with a solution's decisions on it.

- `plot_network_build`: initial capacity and the first-stage capacity added on each edge.
- `plot_scenario_flows`: the second-stage routing in one demand scenario under a fixed build:
  flow and utilization per edge, and how much of each commodity's demand went unmet.
- `plot_build_comparison` / `plot_flows_comparison`: the same views as small multiples, one
  panel per solver, on shared scales so panels are directly comparable.

Layout is left-to-right by hops from the producers unless explicit `positions` are given.
Edge width encodes capacity (builds) or flow (scenarios); edge color encodes capacity added or
utilization on a one-hue sequential scale; gray edges have none. Opposite-direction edges are
drawn as two arcs so both stay visible.
"""

import math
from collections.abc import Mapping

import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from ncf.evaluation import ScenarioRecourse, evaluate_recourse, solve_scenario_flows
from ncf.instance import Instance
from ncf.scenarios import Scenario, ScenarioSet
from ncf.viz.style import AXIS, INK, INK_SECONDARY, SURFACE, sequential_cmap

Edge = tuple[str, str]
Build = Mapping[Edge, float]
Positions = Mapping[str, tuple[float, float]]

_TOL = 1e-6
_MIN_WIDTH, _MAX_WIDTH = 1.0, 7.0  # edge line widths in points
_ARC_RAD = 0.18  # curvature for opposite-direction edge pairs
_NODE_SHRINK = 11.0  # points between an arrow's end and its node's center
# Edge labels sit this far along the edge from its source, not at the midpoint: edges that
# cross (e.g. a->d and b->c in a 2x2 grid) share a midpoint, so midpoint labels stack.
_LABEL_T = 0.35


def node_positions(
    instance: Instance, positions: Positions | None = None
) -> dict[str, tuple[float, float]]:
    """Node coordinates: the given ones, or a left-to-right layered layout.

    The default puts each node in a column by its fewest hops from any producer (producers at
    the left, consumers to the right); nodes unreachable from producers go in a last column.

    Args:
        instance: The network.
        positions: Optional explicit (x, y) per node id; must cover every node.

    Raises:
        ValueError: If `positions` misses a node.
    """
    if positions is not None:
        missing = set(instance.nodes) - set(positions)
        if missing:
            raise ValueError(f"positions is missing nodes {sorted(missing)}.")
        return {node: (float(x), float(y)) for node, (x, y) in positions.items()}

    graph = instance.graph()
    producers = {c.producer for c in instance.commodities.values()}
    hops = nx.multi_source_dijkstra_path_length(graph, producers) if producers else {}
    last = max(hops.values(), default=0) + 1
    layered: nx.DiGraph[str] = nx.DiGraph()
    for node in sorted(instance.nodes, key=lambda n: (hops.get(n, last), n)):
        layered.add_node(node, layer=hops.get(node, last))
    layout = nx.multipartite_layout(layered, subset_key="layer", align="vertical")
    return {node: (float(x), float(y)) for node, (x, y) in layout.items()}


def plot_network_build(
    instance: Instance,
    build: Build | None = None,
    *,
    positions: Positions | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    max_build: float | None = None,
    max_capacity: float | None = None,
    colorbar: bool = True,
    node_legend: bool = True,
) -> Figure:
    """Draw initial capacity and capacity added per edge.

    Edge width is total capacity (initial + added); color is the capacity added (gray where
    nothing was added); labels read "initial + added".

    Args:
        instance: The network.
        build: Capacity added per edge (e.g. `Solution.build`); None draws the bare network.
        positions: Optional explicit node coordinates.
        title: Panel title.
        ax: Axes to draw into; a new figure is created if None.
        max_build: Top of the color scale (pass a shared value across panels to compare).
        max_capacity: Capacity drawn at full width (shared across panels to compare).
        colorbar: Whether to attach a colorbar for capacity added.
        node_legend: Whether to draw the node-role legend.

    Returns:
        The figure containing the drawing.
    """
    fig, ax = _figure_and_axes(ax)
    build = build or {}
    added = {e: max(0.0, build.get(e, 0.0)) for e in instance.edges}
    total = {e: instance.edges[e].capacity + added[e] for e in instance.edges}
    max_build = max_build if max_build is not None else max(added.values(), default=0.0)
    max_capacity = max_capacity if max_capacity is not None else max(total.values(), default=1.0)
    norm = Normalize(0.0, max(max_build, _TOL))
    cmap = sequential_cmap()

    widths = {e: _width(total[e], max_capacity) for e in instance.edges}
    colors = {e: _to_hex(cmap(norm(added[e]))) if added[e] > _TOL else AXIS for e in instance.edges}
    labels = {
        e: f"{instance.edges[e].capacity:.3g}" + (f" + {added[e]:.1f}" if added[e] > _TOL else "")
        for e in instance.edges
    }
    _draw(
        ax,
        instance,
        node_positions(instance, positions),
        widths,
        colors,
        labels,
        {},
        node_legend=node_legend,
    )
    ax.set_title(
        title or ("Network capacity" if not build else "Capacity added"),
        loc="left",
        fontsize=11,
        color=INK,
    )
    if colorbar and max_build > _TOL:
        _colorbar(fig, ax, norm, "Capacity added (units)")
    return fig


def plot_build_comparison(
    instance: Instance,
    builds: Mapping[str, Build],
    *,
    positions: Positions | None = None,
    ncols: int = 2,
    title: str | None = None,
) -> Figure:
    """One `plot_network_build` panel per named build, on shared width and color scales.

    Args:
        instance: The network.
        builds: Label (e.g. solver name) -> capacity added per edge.
        positions: Optional explicit node coordinates.
        ncols: Panels per row.
        title: Optional figure title.

    Returns:
        The figure with one panel per build and one shared colorbar.
    """
    max_build = max((max(b.values(), default=0.0) for b in builds.values()), default=0.0)
    max_capacity = max(
        (
            instance.edges[e].capacity + max(0.0, b.get(e, 0.0))
            for b in builds.values()
            for e in instance.edges
        ),
        default=1.0,
    )
    fig, axes = _panel_grid(len(builds), ncols)
    for i, (ax, (label, build)) in enumerate(zip(axes, builds.items(), strict=False)):
        plot_network_build(
            instance,
            build,
            positions=positions,
            title=label,
            ax=ax,
            max_build=max_build,
            max_capacity=max_capacity,
            colorbar=False,
            node_legend=i == 0,
        )
    if max_build > _TOL:
        _colorbar(fig, axes, Normalize(0.0, max_build), "Capacity added (units)")
    if title:
        fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    return fig


def plot_scenario_flows(
    instance: Instance,
    build: Build,
    scenario: Scenario,
    *,
    commodity: str | None = None,
    positions: Positions | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    max_capacity: float | None = None,
    colorbar: bool = True,
    recourse: ScenarioRecourse | None = None,
    node_legend: bool = True,
) -> Figure:
    """Draw the optimal routing in one scenario under a fixed build.

    Edge width is the flow; color is utilization (flow / capacity, 0 to 1; gray edges carry
    nothing); labels read "flow / capacity". Each consumer is annotated with its commodities'
    demand and how much went unmet.

    Args:
        instance: The network.
        build: Capacity added per edge (must cover every edge).
        scenario: The demand realization to route.
        commodity: Show only this commodity's flows (default: all commodities summed).
        positions: Optional explicit node coordinates.
        title: Panel title; defaults to stating the scenario's recourse cost.
        ax: Axes to draw into; a new figure is created if None.
        max_capacity: Flow drawn at full width (shared across panels to compare).
        colorbar: Whether to attach the utilization colorbar.
        recourse: A precomputed `solve_scenario_flows` result, to avoid re-solving.
        node_legend: Whether to draw the node-role legend.

    Returns:
        The figure containing the drawing.
    """
    fig, ax = _figure_and_axes(ax)
    recourse = recourse or solve_scenario_flows(instance, dict(build), scenario)
    capacity = {e: instance.edges[e].capacity + max(0.0, build.get(e, 0.0)) for e in instance.edges}
    flow = {e: recourse.edge_flow(e, commodity) for e in instance.edges}
    max_capacity = max_capacity if max_capacity is not None else max(capacity.values(), default=1.0)
    norm = Normalize(0.0, 1.0)
    cmap = sequential_cmap()

    widths = {e: _width(flow[e], max_capacity) for e in instance.edges}
    colors = {
        e: _to_hex(cmap(norm(flow[e] / capacity[e])))
        if flow[e] > _TOL and capacity[e] > 0
        else AXIS
        for e in instance.edges
    }
    labels = {e: f"{flow[e]:.1f} / {capacity[e]:.1f}" for e in instance.edges}
    notes = _demand_notes(instance, scenario, recourse, commodity)
    _draw(
        ax,
        instance,
        node_positions(instance, positions),
        widths,
        colors,
        labels,
        notes,
        node_legend=node_legend,
    )
    default_title = f"Scenario flows (recourse cost {recourse.cost:.1f})"
    ax.set_title(title or default_title, loc="left", fontsize=11, color=INK)
    if colorbar:
        _colorbar(fig, ax, norm, "Utilization (flow / capacity)")
    return fig


def plot_flows_comparison(
    instance: Instance,
    builds: Mapping[str, Build],
    scenario: Scenario,
    *,
    commodity: str | None = None,
    positions: Positions | None = None,
    ncols: int = 2,
    title: str | None = None,
) -> Figure:
    """The same scenario routed under each named build, on shared scales.

    Args:
        instance: The network.
        builds: Label (e.g. solver name) -> capacity added per edge.
        scenario: The demand realization to route under every build.
        commodity: Show only this commodity's flows (default: all summed).
        positions: Optional explicit node coordinates.
        ncols: Panels per row.
        title: Optional figure title.

    Returns:
        The figure with one panel per build and one shared utilization colorbar.
    """
    recourses = {
        label: solve_scenario_flows(instance, dict(b), scenario) for label, b in builds.items()
    }
    max_capacity = max(
        (
            instance.edges[e].capacity + max(0.0, b.get(e, 0.0))
            for b in builds.values()
            for e in instance.edges
        ),
        default=1.0,
    )
    fig, axes = _panel_grid(len(builds), ncols)
    for i, (ax, (label, build)) in enumerate(zip(axes, builds.items(), strict=False)):
        plot_scenario_flows(
            instance,
            build,
            scenario,
            commodity=commodity,
            positions=positions,
            title=f"{label}: recourse cost {recourses[label].cost:.1f}",
            ax=ax,
            max_capacity=max_capacity,
            colorbar=False,
            recourse=recourses[label],
            node_legend=i == 0,
        )
    _colorbar(fig, axes, Normalize(0.0, 1.0), "Utilization (flow / capacity)")
    if title:
        fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    return fig


def select_scenario(
    instance: Instance, build: Build, scenarios: ScenarioSet, quantile: float = 1.0
) -> Scenario:
    """Pick the scenario at a given quantile of recourse cost under `build`.

    quantile = 1.0 is the most expensive scenario (a tail case worth looking at), 0.5 the
    median, 0.0 the cheapest.

    Raises:
        ValueError: If quantile is outside [0, 1].
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1]; got {quantile}.")
    costs, _ = evaluate_recourse(instance, dict(build), scenarios)
    order = np.argsort(costs, kind="stable")
    return scenarios.scenarios[int(order[round(quantile * (len(order) - 1))])]


# --- Drawing helpers ---


def _draw(
    ax: Axes,
    instance: Instance,
    positions: Mapping[str, tuple[float, float]],
    widths: Mapping[Edge, float],
    colors: Mapping[Edge, str],
    labels: Mapping[Edge, str],
    notes: Mapping[str, str],
    *,
    node_legend: bool = True,
) -> None:
    """Draw edges (arrows with labels), nodes by role, node names, and node notes."""
    for edge in instance.edges:
        src, dest = edge
        rad = _ARC_RAD if (dest, src) in instance.edges else 0.0
        (x1, y1), (x2, y2) = positions[src], positions[dest]
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=8 + 1.5 * widths[edge],
                linewidth=widths[edge],
                color=colors[edge],
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=_NODE_SHRINK,
                shrinkB=_NODE_SHRINK,
                zorder=1,
            )
        )
        lx, ly = _point_on_edge((x1, y1), (x2, y2), rad, _LABEL_T)
        ax.text(
            lx,
            ly,
            labels[edge],
            fontsize=8,
            color=INK_SECONDARY,
            ha="center",
            va="center",
            zorder=3,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none"},
        )

    roles = _node_roles(instance)
    for role, (marker, face, edge_color, size) in _ROLE_STYLE.items():
        nodes = [n for n in instance.nodes if roles[n] == role]
        if nodes:
            ax.scatter(
                [positions[n][0] for n in nodes],
                [positions[n][1] for n in nodes],
                marker=marker,
                s=size,
                c=face,
                edgecolors=edge_color,
                linewidths=1.5,
                zorder=4,
            )
    for node in instance.nodes:
        _label_node(ax, node, positions, notes.get(node))

    present = [role for role in _ROLE_STYLE if role in roles.values()]
    if node_legend:
        _node_legend(ax, present)
    ax.set_aspect("equal")
    ax.margins(0.22)
    ax.set_axis_off()


def _node_legend(ax: Axes, present: list[str]) -> None:
    ax.legend(
        handles=[_role_handle(role) for role in present],
        loc="lower left",
        bbox_to_anchor=(0.0, -0.08),
        ncol=len(present),
        frameon=False,
        fontsize=8,
        labelcolor=INK_SECONDARY,
        handletextpad=0.3,
        columnspacing=1.2,
    )


def _point_on_edge(
    p0: tuple[float, float], p2: tuple[float, float], rad: float, t: float
) -> tuple[float, float]:
    """Point at parameter t on matplotlib's arc3 curve from p0 to p2 (straight when rad = 0).

    arc3 is a quadratic Bezier with control point midpoint + rad * (dy, -dx); the equal aspect
    set in `_draw` keeps data and display coordinates in proportion, so this matches the
    drawn curve.
    """
    (x0, y0), (x2, y2) = p0, p2
    cx = (x0 + x2) / 2 + rad * (y2 - y0)
    cy = (y0 + y2) / 2 - rad * (x2 - x0)
    u = 1.0 - t
    return (u * u * x0 + 2 * u * t * cx + t * t * x2, u * u * y0 + 2 * u * t * cy + t * t * y2)


def _label_node(
    ax: Axes, node: str, positions: Mapping[str, tuple[float, float]], note: str | None
) -> None:
    """Name (and optional note) on the side of the node facing away from the drawing's center.

    Edges mostly run left to right, so labels left of producers, right of consumers, and
    above/below middle nodes stay clear of the arrows arriving at and leaving each node.
    """
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    x, y = positions[node]
    dx = (x - (min(xs) + max(xs)) / 2) / max(max(xs) - min(xs), 1e-9)
    dy = (y - (min(ys) + max(ys)) / 2) / max(max(ys) - min(ys), 1e-9)
    if abs(dx) >= abs(dy) and abs(dx) > 1e-9:
        side = 1 if dx > 0 else -1  # right or left
        ha = "left" if side > 0 else "right"
        name_at, name_va = (12 * side, 0), "center"
        note_at, note_va = (12 * side, -8), "top"
    else:
        side = 1 if dy >= 0 else -1  # above or below
        ha = "center"
        name_at, name_va = (0, 11 * side), ("bottom" if side > 0 else "top")
        note_at, note_va = (0, 24 * side), ("bottom" if side > 0 else "top")
    ax.annotate(
        node,
        (x, y),
        xytext=name_at,
        textcoords="offset points",
        ha=ha,
        va=name_va,
        fontsize=9,
        color=INK,
        zorder=5,
    )
    if note:
        ax.annotate(
            note,
            (x, y),
            xytext=note_at,
            textcoords="offset points",
            ha=ha,
            va=note_va,
            fontsize=8,
            color=INK_SECONDARY,
            zorder=5,
        )


# role -> (marker, face color, edge color, scatter size)
_ROLE_STYLE: dict[str, tuple[str, str, str, float]] = {
    "producer": ("s", INK, INK, 110.0),
    "consumer": ("o", SURFACE, INK, 120.0),
    "producer & consumer": ("D", INK, INK, 90.0),
    "transit": ("o", AXIS, AXIS, 60.0),
}


def _node_roles(instance: Instance) -> dict[str, str]:
    producers = {c.producer for c in instance.commodities.values()}
    consumers = {c.consumer for c in instance.commodities.values()}
    roles = {}
    for node in instance.nodes:
        if node in producers and node in consumers:
            roles[node] = "producer & consumer"
        elif node in producers:
            roles[node] = "producer"
        elif node in consumers:
            roles[node] = "consumer"
        else:
            roles[node] = "transit"
    return roles


def _role_handle(role: str) -> Line2D:
    marker, face, edge_color, _ = _ROLE_STYLE[role]
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=marker,
        markersize=7,
        markerfacecolor=face,
        markeredgecolor=edge_color,
        markeredgewidth=1.5,
        label=role,
    )


def _demand_notes(
    instance: Instance, scenario: Scenario, recourse: ScenarioRecourse, commodity: str | None
) -> dict[str, str]:
    """Per consumer node, one line per commodity: demand and how much went unmet."""
    lines: dict[str, list[str]] = {}
    for k, c in instance.commodities.items():
        if commodity is not None and k != commodity:
            continue
        demand, unmet = scenario.demand[k], recourse.unmet.get(k, 0.0)
        text = (
            f"{k}: {unmet:.1f} of {demand:.1f} unmet" if unmet > _TOL else f"{k}: {demand:.1f} met"
        )
        lines.setdefault(c.consumer, []).append(text)
    return {node: "\n".join(text) for node, text in lines.items()}


def _width(value: float, full_scale: float) -> float:
    if full_scale <= 0 or math.isnan(value):
        return _MIN_WIDTH
    return _MIN_WIDTH + (_MAX_WIDTH - _MIN_WIDTH) * min(max(value, 0.0) / full_scale, 1.0)


def _to_hex(rgba: tuple[float, float, float, float]) -> str:
    r, g, b, _ = rgba
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def _colorbar(fig: Figure, ax: Axes | list[Axes], norm: Normalize, label: str) -> None:
    mappable = ScalarMappable(norm=norm, cmap=sequential_cmap())
    bar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label(label, color=INK_SECONDARY, fontsize=9)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    bar.outline.set_visible(False)


def _figure_and_axes(ax: Axes | None) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.get_figure(root=True), ax  # type: ignore[return-value]
    fig = Figure(figsize=(7.5, 5.0), layout="constrained")
    return fig, fig.add_subplot()


def _panel_grid(count: int, ncols: int) -> tuple[Figure, list[Axes]]:
    """A figure with `count` panels in rows of `ncols`; unused cells are removed."""
    ncols = max(1, min(ncols, count))
    nrows = math.ceil(count / ncols)
    fig = Figure(figsize=(6.5 * ncols, 4.0 * nrows), layout="constrained")
    axes = list(np.atleast_1d(fig.subplots(nrows, ncols)).flat)
    for extra in axes[count:]:
        extra.remove()
    return fig, axes[:count]
