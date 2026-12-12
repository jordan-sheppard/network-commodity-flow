"""Tests for the visualization package.

Drawing is checked by smoke tests (the figure renders, the expected artists exist); the
logic behind the drawings (layout, scenario selection, aggregation, styles) is checked
exactly.
"""

import math
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from ncf.harness import Row  # noqa: E402
from ncf.instance import Commodity, Edge, Instance, Node  # noqa: E402
from ncf.scenarios import Scenario, ScenarioSet  # noqa: E402
from ncf.viz import metrics, network  # noqa: E402
from ncf.viz.style import (  # noqa: E402
    SERIES_COLORS,
    SERIES_MARKERS,
    TooManySeriesError,
    series_styles,
)

EDGES = [("a", "b"), ("b", "d"), ("a", "c"), ("c", "d"), ("b", "c"), ("c", "b")]


def _diamond() -> Instance:
    """Diamond a -> {b, c} -> d plus an antiparallel pair b <-> c; caps 3."""
    nodes = {n: Node(n) for n in "abcd"}
    edges = {(s, t): Edge(s, t, 3.0, 1.0) for s, t in EDGES}
    return Instance(nodes, edges, {"x": Commodity("x", "a", "d", 10.0)}, budget=10.0)


def _build(**units: float) -> dict[tuple[str, str], float]:
    build = dict.fromkeys(EDGES, 0.0)
    for key, value in units.items():
        build[(key[0], key[1])] = value
    return build


def _series_y(fig: Figure, label: str) -> list[float]:
    """Y data of the errorbar series named `label` in the figure's first axes."""
    container = next(c for c in fig.axes[0].containers if c.get_label() == label)
    return [float(y) for y in container.lines[0].get_ydata()]


def _render(fig: Figure, tmp_path: Path) -> None:
    path = tmp_path / "figure.png"
    fig.savefig(path)
    assert path.stat().st_size > 0


def _rows() -> list[Row]:
    """Two solvers x N in {10, 100} x 2 replications; solver b's first N=10 rep is infeasible."""
    rows: list[Row] = []
    for solver, offset in (("a", 0.0), ("b", 5.0)):
        for n in (10, 100):
            for rep in range(2):
                infeasible = solver == "b" and n == 10 and rep == 0
                value = math.nan if infeasible else offset + n / 10 + rep
                row: Row = {
                    "solver": solver,
                    "n": n,
                    "replication": rep,
                    "objective": value,
                    "eval_mean": value,
                    "units_built": value,
                    "eval_violation_probability": math.nan if infeasible else 0.1 * (rep + 1),
                    "eval_recourse_cvar": value,
                }
                if not infeasible:
                    row["build:a->b"] = value
                    row["build:b->d"] = 1.0
                rows.append(row)
    return rows


# --- Style ---


def test_series_styles_follow_given_order() -> None:
    styles = series_styles(["x", "y", "z"])

    assert [s.color for s in styles.values()] == list(SERIES_COLORS[:3])
    assert [s.marker for s in styles.values()] == list(SERIES_MARKERS[:3])


def test_too_many_series_raises() -> None:
    with pytest.raises(TooManySeriesError):
        series_styles([str(i) for i in range(len(SERIES_COLORS) + 1)])


# --- Layout ---


def test_default_layout_columns_follow_hops_from_producers() -> None:
    positions = network.node_positions(_diamond())

    assert positions["a"][0] < positions["b"][0] == pytest.approx(positions["c"][0])
    assert positions["b"][0] < positions["d"][0]
    assert positions["b"][1] != pytest.approx(positions["c"][1])


def test_default_layout_is_deterministic() -> None:
    assert network.node_positions(_diamond()) == network.node_positions(_diamond())


def test_explicit_positions_override_layout() -> None:
    given = {"a": (0, 0), "b": (1, 1), "c": (1, -1), "d": (2, 0)}

    assert network.node_positions(_diamond(), given) == {
        k: (float(x), float(y)) for k, (x, y) in given.items()
    }


def test_positions_missing_a_node_raise() -> None:
    with pytest.raises(ValueError, match="missing"):
        network.node_positions(_diamond(), {"a": (0.0, 0.0)})


# --- Network drawings ---


def test_plot_network_build_draws_every_edge(tmp_path: Path) -> None:
    fig = network.plot_network_build(_diamond(), _build(ab=2.0))
    ax = fig.axes[0]

    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == len(EDGES)
    texts = {t.get_text() for t in ax.texts}
    assert "3 + 2.0" in texts  # the built edge reads "initial + added"
    assert "3" in texts  # unbuilt edges show only their capacity
    assert len(fig.axes) == 2  # the drawing plus its colorbar
    _render(fig, tmp_path)


def test_plot_network_build_without_build_has_no_colorbar(tmp_path: Path) -> None:
    fig = network.plot_network_build(_diamond())

    assert len(fig.axes) == 1
    _render(fig, tmp_path)


def test_plot_scenario_flows_labels_flow_and_unmet(tmp_path: Path) -> None:
    fig = network.plot_scenario_flows(_diamond(), _build(), Scenario({"x": 7.0}, 1.0))
    ax = fig.axes[0]
    texts = {t.get_text() for t in ax.texts}

    assert "3.0 / 3.0" in texts  # a saturated edge
    assert "x: 1.0 of 7.0 unmet" in texts
    assert "10.0" in ax.get_title(loc="left")  # recourse cost = 1 unmet unit x penalty 10
    _render(fig, tmp_path)


def test_comparisons_make_one_panel_per_build(tmp_path: Path) -> None:
    builds = {"none": _build(), "some": _build(ab=1.0, bd=1.0), "more": _build(ab=3.0)}
    build_fig = network.plot_build_comparison(_diamond(), builds, ncols=2)
    flow_fig = network.plot_flows_comparison(_diamond(), builds, Scenario({"x": 7.0}, 1.0))

    for fig in (build_fig, flow_fig):
        titled = [ax for ax in fig.axes if ax.get_title(loc="left")]
        assert len(titled) == len(builds)
        _render(fig, tmp_path)


def test_select_scenario_by_cost_quantile() -> None:
    scenarios = ScenarioSet.equiprobable([{"x": d} for d in (8.0, 2.0, 7.0, 5.0)])
    # With no build, capacity into d is 6: recourse costs 20, 0, 10, 0.
    pick = {q: network.select_scenario(_diamond(), _build(), scenarios, q) for q in (0, 1)}

    assert pick[1].demand["x"] == 8.0
    assert pick[0].demand["x"] == 2.0  # ties broken by scenario order
    with pytest.raises(ValueError):
        network.select_scenario(_diamond(), _build(), scenarios, 1.5)


# --- Metric charts ---


def test_mean_builds_average_feasible_replications() -> None:
    builds = metrics.mean_builds(_rows())  # largest N = 100

    assert builds["a"] == {("a", "b"): pytest.approx(10.5), ("b", "d"): 1.0}
    assert builds["b"][("a", "b")] == pytest.approx(15.5)
    # N = 10: solver b has only its second (feasible) replication.
    assert metrics.mean_builds(_rows(), n=10)["b"][("a", "b")] == pytest.approx(7.0)


def test_metric_vs_n_skips_nan_and_uses_log_axis(tmp_path: Path) -> None:
    fig = metrics.plot_metric_vs_n(_rows(), "eval_mean", ylabel="cost", reference=(5.0, "ref"))
    ax = fig.axes[0]

    assert ax.get_xscale() == "log"  # N spans 10x
    assert _series_y(fig, "a") == pytest.approx([1.5, 10.5])
    assert _series_y(fig, "b") == pytest.approx([7.0, 15.5])  # NaN replication left out
    _render(fig, tmp_path)


def test_metric_vs_n_accepts_a_function() -> None:
    fig = metrics.plot_metric_vs_n(_rows(), lambda row: 2.0 * float(row["n"]), ylabel="2N")

    assert _series_y(fig, "a") == pytest.approx([20.0, 200.0])


def test_dashboard_tradeoff_and_edge_builds_render(tmp_path: Path) -> None:
    dashboard = metrics.results_dashboard(_rows(), violation_target=0.1, title="test")
    assert len(dashboard.axes) == 6
    _render(dashboard, tmp_path)

    _render(metrics.plot_risk_tradeoff(_rows(), reference=(0.1, "target")), tmp_path)

    bars = metrics.plot_edge_builds(_rows())
    assert len(bars.axes[0].patches) == 2 * 2  # 2 solvers x 2 edges
    _render(bars, tmp_path)


def test_solver_colors_are_stable_across_charts() -> None:
    rows = _rows()
    styles = series_styles(metrics.solver_names(rows))
    only_b = [row for row in rows if row["solver"] == "b"]
    fig = metrics.plot_metric_vs_n(only_b, "eval_mean", ylabel="cost", styles=styles)
    container = next(c for c in fig.axes[0].containers if c.get_label() == "b")

    assert container.lines[0].get_color() == SERIES_COLORS[1]
