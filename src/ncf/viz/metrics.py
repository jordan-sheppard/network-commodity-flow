"""Charts of experiment results: one series per solver, metrics against the SAA sample size N.

Every function takes the rows produced by `ncf.harness.run_experiments` (or read back with
`ncf.harness.read_csv`). Points are means over a setting's replications with +/- 1 standard
error bars; replications without a solution (NaN values) are left out of the mean.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ncf.harness import Row, build_from_row
from ncf.viz.style import (
    INK,
    INK_SECONDARY,
    LINE_WIDTH,
    MARKER_SIZE,
    REFERENCE_DASHES,
    SURFACE,
    SeriesStyle,
    series_styles,
    style_axes,
)

Metric = str | Callable[[Row], float]


def solver_names(rows: Sequence[Row]) -> list[str]:
    """Solver labels in order of first appearance (the config's order), for stable colors."""
    return list(dict.fromkeys(str(row["solver"]) for row in rows))


def plot_metric_vs_n(
    rows: Sequence[Row],
    metric: Metric,
    *,
    ylabel: str,
    title: str | None = None,
    reference: tuple[float, str] | None = None,
    error_bars: bool = True,
    ax: Axes | None = None,
    styles: Mapping[str, SeriesStyle] | None = None,
) -> Figure:
    """Line chart of one metric against N, one line per solver.

    Args:
        rows: Experiment rows.
        metric: A row column (e.g. "eval_mean") or a function computing a value from a row.
        ylabel: Y-axis label, including units.
        title: Optional chart title.
        reference: Optional (value, name) drawn as a dashed reference line, e.g. a target.
        error_bars: Whether to draw +/- 1 standard error across replications.
        ax: Axes to draw into; a new figure is created if None.
        styles: Solver -> style; defaults to palette order of first appearance.

    Returns:
        The figure containing the chart.
    """
    fig, ax = _figure_and_axes(ax, figsize=(6.0, 4.0))
    styles = styles if styles is not None else series_styles(solver_names(rows))
    values = _values_by_solver_and_n(rows, metric)

    for solver, by_n in values.items():
        ns = sorted(by_n)
        stats = [_mean_se(by_n[n]) for n in ns]
        means = [m for m, _ in stats]
        errors = [0.0 if math.isnan(se) else se for _, se in stats]
        style = styles[solver]
        ax.errorbar(
            ns,
            means,
            yerr=errors if error_bars else None,
            color=style.color,
            marker=style.marker,
            markersize=MARKER_SIZE,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            linewidth=LINE_WIDTH,
            elinewidth=1.2,
            capsize=0,
            label=solver,
        )

    _format_n_axis(ax, rows)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    if reference is not None:
        _reference_line(ax, *reference)
    style_axes(ax)
    return fig


def plot_risk_tradeoff(
    rows: Sequence[Row],
    risk_metric: Metric = "eval_violation_probability",
    *,
    cost_metric: Metric = "eval_mean",
    xlabel: str = "Out-of-sample expected cost",
    ylabel: str = "Out-of-sample P(violation)",
    title: str | None = None,
    reference: tuple[float, str] | None = None,
    ax: Axes | None = None,
    styles: Mapping[str, SeriesStyle] | None = None,
) -> Figure:
    """Cost against risk, one path per solver through its sample sizes.

    Each solver's points (one per N, means over replications) are joined in order of
    increasing N; hollow markers are the smaller sample sizes and the filled marker is the
    largest, so the path shows where each method ends up as N grows.

    Args:
        rows: Experiment rows.
        risk_metric: Y value (e.g. violation probability, or "eval_recourse_cvar").
        cost_metric: X value.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Optional chart title.
        reference: Optional (value, name) horizontal reference line, e.g. the epsilon target.
        ax: Axes to draw into; a new figure is created if None.
        styles: Solver -> style; defaults to palette order of first appearance.

    Returns:
        The figure containing the chart.
    """
    fig, ax = _figure_and_axes(ax, figsize=(6.0, 4.5))
    styles = styles if styles is not None else series_styles(solver_names(rows))
    costs = _values_by_solver_and_n(rows, cost_metric)
    risks = _values_by_solver_and_n(rows, risk_metric)

    for solver, cost_by_n in costs.items():
        ns = sorted(n for n in cost_by_n if cost_by_n[n] and risks[solver].get(n))
        if not ns:
            continue
        xs = [_mean_se(cost_by_n[n])[0] for n in ns]
        ys = [_mean_se(risks[solver][n])[0] for n in ns]
        style = styles[solver]
        ax.plot(xs, ys, color=style.color, linewidth=LINE_WIDTH, zorder=2)
        # Smaller N: hollow; largest N: filled. The surface ring keeps overlapping marks legible.
        ax.plot(
            xs[:-1],
            ys[:-1],
            linestyle="none",
            marker=style.marker,
            markersize=MARKER_SIZE,
            markerfacecolor=SURFACE,
            markeredgecolor=style.color,
            markeredgewidth=1.8,
            zorder=3,
        )
        ax.plot(
            xs[-1:],
            ys[-1:],
            linestyle="none",
            marker=style.marker,
            markersize=MARKER_SIZE + 1,
            markerfacecolor=style.color,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            zorder=4,
        )

    handles = [_legend_handle(solver, styles[solver]) for solver in costs]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE,
            markerfacecolor=SURFACE,
            markeredgecolor=INK_SECONDARY,
            label="smaller N (hollow) \u2192 largest N (filled)",
        )
    )
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    if reference is not None:
        _reference_line(ax, *reference)
    style_axes(ax, grid_axis="both")
    return fig


def plot_edge_builds(
    rows: Sequence[Row],
    *,
    n: int | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    styles: Mapping[str, SeriesStyle] | None = None,
) -> Figure:
    """Grouped horizontal bars: mean capacity added on each edge, one bar per solver.

    Args:
        rows: Experiment rows (must include the build:<src>-><dest> columns).
        n: Which sample size to show; defaults to the largest N in the rows.
        title: Optional chart title; defaults to naming N.
        ax: Axes to draw into; a new figure is created if None.
        styles: Solver -> style; defaults to palette order of first appearance.

    Returns:
        The figure containing the chart.
    """
    n = n if n is not None else max(int(row["n"]) for row in rows)
    selected = [row for row in rows if int(row["n"]) == n]
    solvers = solver_names(rows)
    styles = styles if styles is not None else series_styles(solvers)

    builds: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    edges: dict[tuple[str, str], None] = {}
    for row in selected:
        for edge, units in build_from_row(row).items():
            builds[str(row["solver"])][edge].append(units)
            edges[edge] = None
    edge_list = list(edges)

    fig, ax = _figure_and_axes(ax, figsize=(7.0, 0.55 * len(edge_list) + 1.5))
    band = 0.8
    bar = band / max(len(solvers), 1)
    for i, solver in enumerate(solvers):
        means = [float(np.mean(builds[solver][e])) if builds[solver][e] else 0.0 for e in edge_list]
        # Top-to-bottom edge order; solvers stacked within each edge's band in legend order.
        ys = [len(edge_list) - 1 - j + band / 2 - bar * (i + 0.5) for j in range(len(edge_list))]
        ax.barh(
            ys,
            means,
            height=bar,
            color=styles[solver].color,
            edgecolor=SURFACE,  # the 2px surface gap between touching bars
            linewidth=1.5,
            label=solver,
        )
    ax.set_yticks(
        [len(edge_list) - 1 - j for j in range(len(edge_list))],
        [f"{src} → {dest}" for src, dest in edge_list],
    )
    ax.set_xlabel("Capacity added (units, mean over replications)")
    ax.set_title(title or f"Capacity added per edge (N = {n})", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    style_axes(ax, grid_axis="x")
    return fig


def results_dashboard(
    rows: Sequence[Row],
    *,
    violation_target: float | None = None,
    title: str | None = None,
) -> Figure:
    """Small multiples of the main metrics against N, sharing one legend.

    Panels: out-of-sample cost, in-sample objective, capacity built, out-of-sample violation
    probability (with the target, if given), out-of-sample recourse CVaR, and the fraction of
    replications that were feasible.

    Args:
        rows: Experiment rows.
        violation_target: If given, drawn as the reference line on the violation panel.
        title: Optional figure title.

    Returns:
        The dashboard figure.
    """
    fig = Figure(figsize=(13.0, 7.5), layout="constrained")
    axes = fig.subplots(2, 3)
    styles = series_styles(solver_names(rows))
    target = (violation_target, f"target {violation_target:.0%}") if violation_target else None
    panels: list[tuple[Metric, str, str, tuple[float, str] | None, bool]] = [
        ("eval_mean", "Expected cost", "Out-of-sample cost", None, True),
        ("objective", "Objective", "In-sample objective (each variant's own)", None, True),
        ("units_built", "Units", "Capacity added", None, True),
        ("eval_violation_probability", "Probability", "Out-of-sample P(violation)", target, True),
        ("eval_recourse_cvar", "Recourse cost", "Out-of-sample recourse CVaR", None, True),
        (_feasible, "Fraction", "Feasible replications", None, False),
    ]
    for ax, (metric, ylabel, panel_title, reference, error_bars) in zip(
        axes.flat, panels, strict=True
    ):
        if metric is _feasible:
            ax.set_ylim(-0.05, 1.05)
        plot_metric_vs_n(
            rows,
            metric,
            ylabel=ylabel,
            title=panel_title,
            reference=reference,
            error_bars=error_bars,
            ax=ax,
            styles=styles,
        )
    handles = [_legend_handle(solver, style) for solver, style in styles.items()]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    if title:
        fig.suptitle(title, color=INK, fontsize=13, x=0.01, ha="left")
    return fig


def mean_builds(
    rows: Sequence[Row], *, n: int | None = None
) -> dict[str, dict[tuple[str, str], float]]:
    """Each solver's capacity added per edge, averaged over its feasible replications at N = n.

    Args:
        rows: Experiment rows (must include the build:<src>-><dest> columns).
        n: Which sample size; defaults to the largest N in the rows.

    Returns:
        Solver -> edge -> mean units added (solvers with no feasible replication are omitted).
    """
    n = n if n is not None else max(int(row["n"]) for row in rows)
    sums: dict[str, dict[tuple[str, str], list[float]]] = {}
    for row in rows:
        if int(row["n"]) != n:
            continue
        for edge, units in build_from_row(row).items():
            sums.setdefault(str(row["solver"]), {}).setdefault(edge, []).append(units)
    return {
        solver: {edge: float(np.mean(values)) for edge, values in by_edge.items()}
        for solver, by_edge in sums.items()
    }


# --- Helpers ---


def _feasible(row: Row) -> float:
    """1 if the replication produced a solution, else 0 (its mean is the feasibility rate)."""
    return 0.0 if math.isnan(float(row["objective"])) else 1.0


def _metric_value(row: Row, metric: Metric) -> float:
    if callable(metric):
        return metric(row)
    return float(row.get(metric, math.nan))


def _values_by_solver_and_n(
    rows: Sequence[Row], metric: Metric
) -> dict[str, dict[int, list[float]]]:
    """Solver -> N -> the metric's finite values over replications (in solver order)."""
    values: dict[str, dict[int, list[float]]] = {name: {} for name in solver_names(rows)}
    for row in rows:
        value = _metric_value(row, metric)
        bucket = values[str(row["solver"])].setdefault(int(row["n"]), [])
        if not math.isnan(value):
            bucket.append(value)
    return values


def _mean_se(values: Sequence[float]) -> tuple[float, float]:
    """Mean and standard error (NaN for no values / NaN error for one value)."""
    if not values:
        return math.nan, math.nan
    array = np.asarray(values, dtype=float)
    se = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else math.nan
    return float(array.mean()), se


def _format_n_axis(ax: Axes, rows: Sequence[Row]) -> None:
    """X axis for N: log scale when N spans 10x or more, ticks exactly at the N values used."""
    ns = sorted({int(row["n"]) for row in rows})
    if ns and ns[-1] >= 10 * ns[0]:
        ax.set_xscale("log")
        ax.minorticks_off()
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("SAA sample size N")


def _reference_line(ax: Axes, value: float, name: str) -> None:
    """Dashed reference line in secondary ink, named with its value at the right end."""
    ax.axhline(value, color=INK_SECONDARY, linewidth=1.5, dashes=REFERENCE_DASHES, zorder=1.5)
    ax.annotate(
        name,
        xy=(1.0, value),
        xycoords=("axes fraction", "data"),
        xytext=(-4, 4),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color=INK_SECONDARY,
    )


def _legend_handle(name: str, style: SeriesStyle) -> Line2D:
    return Line2D(
        [],
        [],
        color=style.color,
        marker=style.marker,
        markersize=MARKER_SIZE,
        markeredgecolor=SURFACE,
        linewidth=LINE_WIDTH,
        label=name,
    )


def _figure_and_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """Use the given axes (and its figure), or make a new figure with one axes."""
    if ax is not None:
        return ax.get_figure(root=True), ax  # type: ignore[return-value]
    fig = Figure(figsize=figsize, layout="constrained")
    return fig, fig.add_subplot()
